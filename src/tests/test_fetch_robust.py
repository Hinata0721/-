"""取得の作りの試験（2026-12-02、ユーザーの依頼「ちゃんと検証してね」）。手動のワークフロー fetch_test.yml から動かす。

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
  *) cat {tmp}/$R; exit 0;;
esac
""")
    os.chmod(sh, os.stat(sh).st_mode | stat.S_IEXEC)
    return sh, st

def unit():
    import importlib
    os.environ["FETCH_BACKOFF"] = "0.05,0.05"; os.environ["FETCH_TRIES"] = "3"
    cases = [
        (["timeout", "good"], True, 2), (["error", "error", "good"], True, 3), (["empty", "good"], True, 2),
        (["partial", "good"], True, 2), (["errpage", "good"], True, 2),
        (["timeout", "timeout", "timeout"], False, 3), (["http403", "http403", "http403"], False, 3), (["http403", "good"], True, 2), (["error", "empty", "partial"], False, 3), (["good"], True, 1),
    ]
    for plan, ok, tries in cases:
        with tempfile.TemporaryDirectory() as tmp:
            sh, st = fake_curl(tmp, plan)
            os.environ["FETCH_CURL"] = sh
            import scrape_official as SO; importlib.reload(SO)
            t = SO.fetch("beforeinfo", "20261202", 1, 1, use_cache=False)
            n = int(open(st).read())
            e = SO.FETCH_LOG[-1]
            if plan[0] == "http403" and not ok: check("fetch 403 の理由がログに残る", "HTTP 403" in e["reason"], e["reason"])
            check(f"fetch {'→'.join(plan)}：{'取れる' if ok else '取れない'}・{tries}回試す",
                  (t is not None) == ok and n == tries and e["ok"] == ok and e["tries"] == tries,
                  f"結果={'ページ' if t else None} 試行={n} 記録={e}")
    os.environ.pop("FETCH_CURL", None)

def whole():
    """本物の公式ページで、直前情報だけ壊して予想全体を動かす（締切の近いレースが多い昼の時刻として動かす）"""
    import importlib
    JST = dt.timezone(dt.timedelta(hours=9))
    day = dt.datetime.now(JST).date()
    now = dt.datetime.combine(day, dt.time(15, 0), JST)
    os.environ["PREDICT_SNAPSHOT"] = "0"; os.environ["FETCH_BACKOFF"] = "0.2,0.5"; os.environ["PREDICT_REFETCH_WAIT"] = "2"
    real = subprocess.run(["which", "curl"], capture_output=True, text=True).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        sh = os.path.join(tmp, "curl")
        # 直前情報（beforeinfo）のページだけ：Rが奇数なら時間切れ、偶数なら途中で切れたページ。ほかのページは本物
        open(sh, "w").write(f"""#!/bin/bash
url="${{@: -1}}"
if [[ "$url" == *beforeinfo* ]]; then
  r=$(echo "$url" | sed -E 's/.*rno=([0-9]+).*/\\1/')
  if (( r % 2 == 1 )); then exit 28; fi
  {real} "$@" | head -c 3000; exit 0
fi
exec {real} "$@"
""")
        os.chmod(sh, 0o755)
        os.environ["FETCH_CURL"] = sh
        import scrape_official as SO; importlib.reload(SO)
        import predict as PR; importlib.reload(PR)
        out = PR.run(day=day, now=now)
    near = [r for r in out["races"] if r.get("near")]
    kinds = {}
    for r in near: kinds[(r["state"], r.get("skip_kind"))] = kinds.get((r["state"], r.get("skip_kind")), 0) + 1
    print("壊した回：締切35分以内のレース", len(near), kinds)
    check("壊した回：締切の近いレースがある", len(near) > 0)
    check("壊した回：取れなかったレースはすべて「取得失敗」", all(r.get("skip_kind") == "fetchfail" for r in near),
          str([(r["venue"], r["rno"], r["state"], r.get("skip_kind")) for r in near if r.get("skip_kind") != "fetchfail"]))
    check("壊した回：おすすめ・通常の見送り・データ不足は0", not any(r["state"] == "bet" or r.get("skip_kind") in ("conf", "data", "value") for r in near))
    check("壊した回：取得失敗のレースにも参考予想12点", all(len(r.get("tickets") or []) == 12 for r in near))
    failed = {(e["jcd"], e["rno"]) for e in SO.FETCH_LOG if e["kind"] == "beforeinfo" and not e["ok"]}
    nfail = sum(1 for e in SO.FETCH_LOG if e["kind"] == "beforeinfo" and not e["ok"])
    check("壊した回：取得の記録に直前情報の失敗が全レース分残る", failed == {(r["jcd"], r["rno"]) for r in near}, f"{len(failed)}R")
    check("壊した回：同じ回のうちに少し待ってもう一度取り直している（1レース2回）", nfail == 2 * len(near), f"{nfail} 件")
    check("壊した回：時間切れは3回試している", all(e["tries"] == 3 for e in SO.FETCH_LOG if e["kind"] == "beforeinfo" and e["rno"] % 2 == 1))
    # 壊さない回（同じ時刻）
    os.environ.pop("FETCH_CURL", None)
    importlib.reload(SO); importlib.reload(PR)
    out2 = PR.run(day=day, now=now)
    near2 = [r for r in out2["races"] if r.get("near")]
    k2 = {}
    for r in near2: k2[(r["state"], r.get("skip_kind"), r.get("model"))] = k2.get((r["state"], r.get("skip_kind"), r.get("model")), 0) + 1
    print("壊さない回：", len(near2), k2)
    judged = [r for r in near2 if r.get("model") == "main"]
    check("壊さない回：本番の予想で判定されたレースがある", len(judged) > 0)
    check("壊さない回：見送り・おすすめはすべてデータがそろった判定", all((r.get("evidence") or {}).get("complete") for r in near2 if r.get("skip_kind") in ("conf", "data", "value") or r["state"] == "bet"))
    check("壊さない回：取得失敗0", not any(r.get("skip_kind") == "fetchfail" for r in near2), str([(r["venue"], r["rno"]) for r in near2 if r.get("skip_kind") == "fetchfail"]))
    for r in near2[:40]:
        ev = r.get("evidence") or {}
        print(f"  {r['venue']}{r['rno']}R {r['state']}/{r.get('skip_kind')}/{r.get('model')} 展示{ev.get('ex_n')}艇 風{ev.get('wind')} 波{ev.get('wave')} そろい={ev.get('complete')} 取得={ev.get('fetch')}")

if __name__ == "__main__":
    unit()
    if os.environ.get("SKIP_WHOLE") != "1": whole()
    print("失敗した試験:", FAILS or "なし")
    sys.exit(1 if FAILS else 0)
