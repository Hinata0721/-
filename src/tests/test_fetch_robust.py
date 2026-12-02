"""取得の作りの試験（2026-12-02、ユーザーの依頼「ちゃんと検証してね」。2026-12-03 公式サイトへの負担を抑える取り方の試験を追加）。手動のワークフロー fetch_test.yml から動かす。

1) fetch() の単体試験：偽の curl（FETCH_CURL）で、時間切れ・通信エラー・空のページ・途中で切れたページ・エラー画面を起こし、
   決めた回数だけ取り直すこと、取り直しで取れた時はそのページを返すこと、最後まで取れない時は None を返して記録することを確かめる。
2) 予想全体の試験：本物の公式ページを使い、直前情報のページだけを壊して predict.run() を動かす。
   取れなかったレースが「見送り（自信度など）」や「データ不足」にならず、「取得失敗」として出ること、
   壊さない回では通常どおり判定されることを確かめる。
"""
import datetime as dt, json, os, stat, subprocess, sys, tempfile
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, ROOT + "/src/scripts")
FAILS = []
def check(name, cond, detail=""):
    print(("OK   " if cond else "FAIL ") + name + (f"  {detail}" if detail else ""), flush=True)
    if not cond: FAILS.append(name)

GOOD = "<html><head></head><body><h2 class=\"heading2_title\">x</h2><table></table>" + "x" * 4000 + "</body></html>"

def fake_curl(tmp, plan):
    """plan: 1回目, 2回目… の結果。'timeout'／'error'／'empty'／'partial'／'errpage'／'good'"""
    st = os.path.join(tmp, "n"); open(st, "w").write("0")
    pages = {"empty": "", "partial": GOOD[:3500], "errpage": "<html><body>" + "y" * 4000 + "</body></html>", "good": GOOD}
    for k, v in pages.items(): open(os.path.join(tmp, k), "w").write(v)
    sh = os.path.join(tmp, "curl")
    cases = "\n".join(f"  {i}) R={p};;" for i, p in enumerate(plan))
    open(sh, "w").write(f"""#!/bin/bash
n=$(cat {st}); echo $((n+1)) > {st}
case $n in
{cases}
  *) R=good;;
esac
case $R in
  timeout) exit 28;;
  error) exit 7;;
  http403) echo "curl: (22) The requested URL returned error: 403" >&2; exit 22;;
  http429) echo "curl: (22) The requested URL returned error: 429" >&2; exit 22;;
  *) cat {tmp}/$R; exit 0;;
esac
""")
    os.chmod(sh, os.stat(sh).st_mode | stat.S_IEXEC)
    return sh, st

def unit():
    import importlib
    os.environ["FETCH_BACKOFF"] = "0.05,0.05"; os.environ["FETCH_TRIES"] = "3"; os.environ["FETCH_GAP"] = "0.01"; os.environ["FETCH_REFUSED_PAUSE"] = "0.3"
    cases = [
        (["timeout", "good"], True, 2), (["error", "error", "good"], True, 3), (["empty", "good"], True, 2),
        (["partial", "good"], True, 2), (["errpage", "good"], True, 2),
        (["timeout", "timeout", "timeout"], False, 3), (["error", "empty", "partial"], False, 3), (["good"], True, 1),
        (["http403", "good"], False, 1), (["http429", "good"], False, 1),   # 断られたらその場で取り直さない
    ]
    for plan, ok, tries in cases:
        with tempfile.TemporaryDirectory() as tmp:
            sh, st = fake_curl(tmp, plan)
            os.environ["FETCH_CURL"] = sh
            import scrape_official as SO; importlib.reload(SO)
            t = SO.fetch("beforeinfo", "20261202", 1, 1, use_cache=False)
            n = int(open(st).read())
            e = SO.FETCH_LOG[-1]
            if plan[0] == "http403": check("fetch 403 の理由がログに残る", "HTTP 403" in e["reason"], e["reason"])
            check(f"fetch {'→'.join(plan)}：{'取れる' if ok else '取れない'}・{tries}回試す",
                  (t is not None) == ok and n == tries and e["ok"] == ok and e["tries"] == tries,
                  f"結果={'ページ' if t else None} 試行={n} 記録={e}")
    # 断られた後：待ってから1回だけ確かめる。確かめで取れたら続け、また断られたらこの回は取らない
    import time as _t
    for plan, want in ((["http403", "good", "good"], "続ける"), (["http403", "http403", "good"], "止める"), (["http429", "http429", "good"], "止める")):
        with tempfile.TemporaryDirectory() as tmp:
            sh, st = fake_curl(tmp, plan)
            os.environ["FETCH_CURL"] = sh
            import scrape_official as SO; importlib.reload(SO)
            t0 = _t.time()
            r1 = SO.fetch("beforeinfo", "20261202", 1, 1, use_cache=False)
            r2 = SO.fetch("beforeinfo", "20261202", 1, 2, use_cache=False)
            waited = _t.time() - t0
            r3 = SO.fetch("beforeinfo", "20261202", 1, 3, use_cache=False)
            n = int(open(st).read())
            if want == "続ける":
                check(f"断られた後 {'→'.join(plan)}：待って確かめ、取れたので続ける",
                      r1 is None and r2 is not None and r3 is not None and n == 3 and waited >= 0.3 and SO._GAP[0] == 0.02,
                      f"試行={n} 待ち={waited:.2f}s 間隔={SO._GAP[0]}")
            else:
                check(f"断られた後 {'→'.join(plan)}：確かめもだめなら、この回は公式に取りに行かない",
                      r1 is None and r2 is None and r3 is None and n == 2 and SO.FETCH_LOG[-1].get("held") and SO.access_summary()["stopped"],
                      f"試行={n} 記録={SO.FETCH_LOG[-1]}")
    # アクセスの間隔：同時に3本で取っても、始まりは FETCH_GAP 秒以上あく
    with tempfile.TemporaryDirectory() as tmp:
        sh, st = fake_curl(tmp, ["good"] * 9)
        os.environ["FETCH_CURL"] = sh; os.environ["FETCH_GAP"] = "0.25"
        import scrape_official as SO; importlib.reload(SO)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(3) as ex: list(ex.map(lambda r: SO.fetch("beforeinfo", "20261202", 1, r, use_cache=False), range(1, 10)))
        ts = sorted(SO.REQ_LOG); gaps = [b - a for a, b in zip(ts, ts[1:])]
        check("同時に3本でも、アクセスの始まりは間隔をあけている", len(ts) == 9 and min(gaps) >= 0.24, f"最小の間隔 {min(gaps):.3f}s")
        os.environ["FETCH_GAP"] = "0.01"
    os.environ.pop("FETCH_CURL", None)

def whole():
    """本物の公式ページで、直前情報だけ壊して予想全体を動かす（締切の近いレースが多い昼の時刻として動かす）。
    昼前に動かす時は、展示が出そろっている前日の15時として動かす。"""
    import importlib
    JST = dt.timezone(dt.timedelta(hours=9))
    nowr = dt.datetime.now(JST)
    day = nowr.date() if nowr.hour >= 16 else nowr.date() - dt.timedelta(days=1)
    now = dt.datetime.combine(day, dt.time(15, 0), JST)
    os.environ.update(PREDICT_SNAPSHOT="0", FETCH_BACKOFF="0.2,0.5", PREDICT_REFETCH_WAIT="2", FETCH_GAP="2", FETCH_REFUSED_PAUSE="5")
    real = subprocess.run(["which", "curl"], capture_output=True, text=True).stdout.strip()
    tmpd = tempfile.mkdtemp()
    def lead(r):
        h, m = map(int, r["deadline"].split(":")); return h * 60 + m - 15 * 60
    def run_with(curl_body, state):
        os.environ["PREDICT_STATE"] = os.path.join(tmpd, state)
        if curl_body:
            sh = os.path.join(tmpd, "curl"); open(sh, "w").write(curl_body); os.chmod(sh, 0o755); os.environ["FETCH_CURL"] = sh
        else:
            os.environ.pop("FETCH_CURL", None)
        import scrape_official as SO; importlib.reload(SO)
        import predict as PR; importlib.reload(PR)
        out = PR.run(day=day, now=now)
        return out, SO
    # 1) 直前情報だけ壊す：Rが奇数なら時間切れ、偶数なら途中で切れたページ。ほかのページは本物
    out, SO = run_with(f"""#!/bin/bash
url="${{@: -1}}"
if [[ "$url" == *beforeinfo* ]]; then
  r=$(echo "$url" | sed -E 's/.*rno=([0-9]+).*/\\1/')
  if (( r % 2 == 1 )); then exit 28; fi
  {real} "$@" | head -c 3000; exit 0
fi
exec {real} "$@"
""", "s_broken.json")
    near = [r for r in out["races"] if r.get("near")]
    tgt = [r for r in near if lead(r) <= 30]
    kinds = {}
    for r in near: kinds[(r["state"], r.get("skip_kind"))] = kinds.get((r["state"], r.get("skip_kind")), 0) + 1
    print(f"壊した回（{day} 15:00 として）：締切35分以内 {len(near)}R・うち直前情報を取る30分以内 {len(tgt)}R", kinds)
    check("壊した回：直前情報を取るレースがある", len(tgt) > 0)
    check("壊した回：取れなかったレースはすべて「取得失敗」", all(r.get("skip_kind") == "fetchfail" for r in tgt),
          str([(r["venue"], r["rno"], r["state"], r.get("skip_kind")) for r in tgt if r.get("skip_kind") != "fetchfail"]))
    check("壊した回：30分より前のレースは取りに行かず「展示前」", all(r.get("skip_kind") == "noex" for r in near if lead(r) > 30))
    check("壊した回：おすすめ・通常の見送り・データ不足は0", not any(r["state"] == "bet" or r.get("skip_kind") in ("conf", "data", "value") for r in near))
    check("壊した回：取得失敗のレースにも参考予想12点", all(len(r.get("tickets") or []) == 12 for r in tgt))
    failed = {(e["jcd"], e["rno"]) for e in SO.FETCH_LOG if e["kind"] == "beforeinfo" and not e["ok"]}
    nfail = sum(1 for e in SO.FETCH_LOG if e["kind"] == "beforeinfo" and not e["ok"])
    check("壊した回：取得の記録に直前情報の失敗が全レース分残る", failed == {(r["jcd"], r["rno"]) for r in tgt}, f"{len(failed)}R")
    check("壊した回：同じ回のうちに少し待ってもう一度取り直している（1レース2回）", nfail == 2 * len(tgt), f"{nfail} 件")
    check("壊した回：時間切れは3回試している", all(e["tries"] == 3 for e in SO.FETCH_LOG if e["kind"] == "beforeinfo" and e["rno"] % 2 == 1))
    # 2) 公式サイトが全部 403 を返す：取り直しを重ねず、待って1回確かめたら、この回はやめる。見送りにはせず「取得失敗」
    out, SO = run_with("""#!/bin/bash
echo "curl: (22) The requested URL returned error: 403" >&2; exit 22
""", "s_403.json")
    near = [r for r in out["races"] if r.get("near")]; tgt = [r for r in near if lead(r) <= 30]
    acc = SO.access_summary()
    print("403の回：", acc, "記録", len(SO.FETCH_LOG), "件")
    check("403の回：アクセスは数件で止まる（同時に取っていた分＋確かめ1件）", acc["requests"] <= 4 and acc["stopped"], str(acc))
    check("403の回：直前情報を取るレースはすべて「取得失敗」（データ不足や自信度の見送りにしない）", all(r.get("skip_kind") == "fetchfail" for r in tgt))
    # 3) 壊さない回を2回続けて動かす（同じ時刻）。2回目は使い回しでアクセスが減り、判定は1回目と同じ
    out1, SO = run_with(None, "s_ok.json"); acc1 = SO.access_summary(); log1 = list(SO.FETCH_LOG)
    out2, SO = run_with(None, "s_ok.json"); acc2 = SO.access_summary(); log2 = list(SO.FETCH_LOG)
    near2 = [r for r in out1["races"] if r.get("near")]
    k2 = {}
    for r in near2: k2[(r["state"], r.get("skip_kind"), r.get("model"))] = k2.get((r["state"], r.get("skip_kind"), r.get("model")), 0) + 1
    by = lambda log: {k: sum(1 for e in log if e["kind"] == k) for k in sorted({e["kind"] for e in log})}
    print("壊さない回 1回目：", len(near2), k2, "アクセス", acc1, by(log1))
    print("壊さない回 2回目：アクセス", acc2, by(log2))
    judged = [r for r in near2 if r.get("model") == "main"]
    check("壊さない回：本番の予想で判定されたレースがある", len(judged) > 0)
    check("壊さない回：見送り・おすすめはすべてデータがそろった判定", all((r.get("evidence") or {}).get("complete") for r in near2 if r.get("skip_kind") in ("conf", "data", "value") or r["state"] == "bet"))
    check("壊さない回：取得失敗0", not any(r.get("skip_kind") == "fetchfail" for r in near2), str([(r["venue"], r["rno"]) for r in near2 if r.get("skip_kind") == "fetchfail"]))
    lim = int(60 / float(os.environ["FETCH_GAP"])) + 1
    check(f"壊さない回：1分あたりのアクセスは{lim}件以下（間隔{os.environ['FETCH_GAP']}秒）", acc1["peak_per_min"] <= lim, str(acc1))
    sig = lambda o: {(r["jcd"], r["rno"]): (r["state"], r.get("skip_kind"), r.get("model"), tuple(r.get("tickets") or [])) for r in o["races"] if r.get("near")}
    check("2回目：判定・買い目は1回目と同じ（使い回しで取りこぼさない）", sig(out1) == sig(out2),
          str([k for k in sig(out1) if sig(out1)[k] != sig(out2).get(k)][:10]))
    check("2回目：出走表・得点率・オッズは取り直さない", not any(e["kind"] in ("racelist", "pointrank", "odds3t", "odds3f", "odds2tf", "oddstf") for e in log2), str(by(log2)))
    check("2回目：アクセスが1回目より少ない", acc2["requests"] < acc1["requests"], f"{acc1['requests']}→{acc2['requests']}")
    check("2回目：展示がそろったレースは前回の結果を使い、そろった判定のまま",
          all((r.get("evidence") or {}).get("complete") for r in out2["races"] if r.get("near") and (r.get("skip_kind") in ("conf", "data", "value") or r["state"] == "bet")))
    for r in near2[:40]:
        ev = r.get("evidence") or {}
        print(f"  {r['venue']}{r['rno']}R {r['state']}/{r.get('skip_kind')}/{r.get('model')} 展示{ev.get('ex_n')}艇 風{ev.get('wind')} 波{ev.get('wave')} そろい={ev.get('complete')} 取得={ev.get('fetch')}")

if __name__ == "__main__":
    unit()
    if os.environ.get("SKIP_WHOLE") != "1": whole()
    print("失敗した試験:", FAILS or "なし")
    sys.exit(1 if FAILS else 0)
