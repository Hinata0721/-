"""10分更新の成否を ops/status.json に記録し、失敗が続いたら GitHub の Issue で知らせる。

  python src/scripts/ops_status.py success
  python src/scripts/ops_status.py failure "<失敗したステップ名>"

- 連続失敗が3回になったら Issue「自動更新が続けて失敗しています」を作る（既にあればコメントを足す）。
- 毎回の実行を runs に記録する（時刻・成否・起動のされ方）。定期実行が回っているかはこれで確認する
- 成功したら連続失敗を0に戻し、開いている Issue に「復旧しました」とコメントして閉じる。
- 失敗の原因が分かるよう、失敗時は ops/last_failure.log にログの最後を保存する（refresh.sh が work/refresh.log に書く）。
Issue 操作には環境変数 GH_TOKEN（Actions の GITHUB_TOKEN）と GITHUB_REPOSITORY を使う。無ければ記録だけ。
"""
import datetime as dt, json, os, subprocess, sys
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
JST = dt.timezone(dt.timedelta(hours=9))
P = f"{ROOT}/ops/status.json"
TITLE = "自動更新が続けて失敗しています"

def gh(*args):
    if not os.environ.get("GH_TOKEN"): return None
    r = subprocess.run(["gh", *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None

def open_issue_number():
    out = gh("issue", "list", "--state", "open", "--search", TITLE, "--json", "number,title")
    try:
        for it in json.loads(out or "[]"):
            if it["title"] == TITLE: return str(it["number"])
    except Exception:
        pass
    return None

def main():
    mode = sys.argv[1]; step = sys.argv[2] if len(sys.argv) > 2 else ""
    os.makedirs(f"{ROOT}/ops", exist_ok=True)
    st = json.load(open(P)) if os.path.exists(P) else dict(consecutive_failures=0, history=[])
    now = dt.datetime.now(JST).strftime("%Y-%m-%d %H:%M")
    run = f"{os.environ.get('GITHUB_SERVER_URL', '')}/{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
    event = os.environ.get("RUN_EVENT", "manual")   # schedule（定期実行）／push／workflow_dispatch
    st["runs"] = (st.get("runs", []) + [dict(at=now, started=os.environ.get("RUN_STARTED", ""), result=mode, event=event, url=run)])[-500:]  # 毎回の記録（定期実行の確認に使う）
    if mode == "success":
        was = st.get("consecutive_failures", 0)
        st["consecutive_failures"] = 0; st["last_success"] = now
        if was >= 3:
            n = open_issue_number()
            if n:
                gh("issue", "comment", n, "--body", f"{now} 復旧しました（{was}回連続の失敗のあと成功）。")
                gh("issue", "close", n)
    else:
        st["consecutive_failures"] = st.get("consecutive_failures", 0) + 1
        st["last_failure"] = now
        tail = ""
        lf = f"{ROOT}/work/refresh.log"
        if os.path.exists(lf):
            tail = "".join(open(lf, encoding="utf-8", errors="replace").readlines()[-60:])
            open(f"{ROOT}/ops/last_failure.log", "w", encoding="utf-8").write(f"{now} step={step}\n{run}\n\n{tail}")
        st["history"] = (st.get("history", []) + [dict(at=now, step=step, run=run)])[-50:]
        if st["consecutive_failures"] >= 3:
            body = (f"{now} 時点で {st['consecutive_failures']} 回続けて失敗しています。\n\n失敗したステップ: {step}\n実行ログ: {run}\n\n"
                    f"ログの最後（ops/last_failure.log にも保存）:\n```\n{tail[-3000:]}\n```\n\n"
                    "このIssueの内容を Claude に貼れば、原因を調べて修正します。")
            n = open_issue_number()
            if n: gh("issue", "comment", n, "--body", body)
            else: gh("issue", "create", "--title", TITLE, "--body", body)
    # 公式ページの取得の件数（今日の分）。失敗が0かをここで確かめる（predict.py が ops/fetch_stats.json に積み上げる）
    try:
        fs = json.load(open(f"{ROOT}/ops/fetch_stats.json"))
        today = dt.datetime.now(JST).strftime("%Y-%m-%d")
        d = fs.get(today)
        if d:
            # 締切前の最後の判定が「取得失敗」だったレース（取り直しても締切までに取れなかった）
            last = {}
            for line in open(f"{ROOT}/work/live_log.jsonl", encoding="utf-8"):
                x = json.loads(line)
                if x.get("day") == today and x.get("at", "")[11:16] <= (x.get("deadline") or ""):
                    last[(x["venue"], x["rno"])] = x
            final_ff = sorted(f"{v}{r}R" for (v, r), x in last.items() if x.get("skip_kind") == "fetchfail" and x["deadline"] <= now[11:16])
            st["fetch_today"] = dict(day=today, runs=d["runs"], pages=d["pages"], failed=d["failed"], ok_after_retry=d["ok_after_retry"],
                                     races_with_failure=len(d["failed_races"]), races_shown_as_fetchfail=len(d["fetchfail_judged"]),
                                     races_fetchfail_at_deadline=len(final_ff), fetchfail_at_deadline=final_ff,
                                     requests=d.get("requests"), peak_per_min=d.get("peak_per_min"),          # 公式サイトへの実際のアクセス数（2026-12-03 から）
                                     max_requests_in_run=d.get("max_requests_in_run"), refused_runs=d.get("refused_runs", 0), held=d.get("held", 0))
    except Exception:
        pass
    json.dump(st, open(P, "w"), ensure_ascii=False, indent=1)
    print(mode, st.get("consecutive_failures"))

if __name__ == "__main__":
    main()
