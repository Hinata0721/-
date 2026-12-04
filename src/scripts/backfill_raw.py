"""抜けている公式の番組表（B）・競走成績（K）を取り直す（2026-12-04。2023-05-11〜31 などの抜け埋め）。

- 2022-01-01 から昨日まで（番組表は今日まで）で、raw/ に無い日だけを公式ダウンロード（mbrace）から取る。
- 公式に負担をかけないよう、1件ずつ・間を空けて取る（FETCH_GAP 秒）。一度に取るのは最大 MAX_FILES 件。
- 取れなかった日（公式に無い・断られた）はそのまま残し、ops/backfill_raw.json に記録する。
- 既存のファイルは触らない。work/*.parquet は次の定期更新（refresh.sh の parsed.stamp）で自動的に作り直される。
"""
import argparse, datetime as dt, json, os, subprocess, time

ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
BASE = "https://www1.mbrace.or.jp/od2"
JST = dt.timezone(dt.timedelta(hours=9))

def missing(kind, start, end):
    have = {f[1:7] for f in os.listdir(f"{ROOT}/raw/{kind}") if f.endswith(".lzh") and os.path.getsize(f"{ROOT}/raw/{kind}/{f}") > 0}
    out, d = [], start
    while d <= end:
        if f"{d:%y%m%d}" not in have: out.append(d)
        d += dt.timedelta(days=1)
    return out

def get(kind, d):
    fn = f"{kind.lower()}{d:%y%m%d}.lzh"
    out = f"{ROOT}/raw/{kind}/{fn}"
    url = f"{BASE}/{kind}/{d:%Y%m}/{fn}"
    r = subprocess.run(["curl", "-s", "-f", "-m", "60", "-o", out, "-w", "%{http_code}", url], capture_output=True, text=True)
    code = r.stdout.strip()
    if r.returncode != 0 or not os.path.exists(out) or os.path.getsize(out) == 0:
        if os.path.exists(out): os.remove(out)
        return dict(kind=kind, date=str(d), status="fail", http=code, curl=r.returncode)
    return dict(kind=kind, date=str(d), status="ok", http=code, bytes=os.path.getsize(out))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="2022-01-01")
    ap.add_argument("--max-files", type=int, default=120)
    ap.add_argument("--gap", type=float, default=float(os.environ.get("FETCH_GAP", "3")))
    a = ap.parse_args()
    today = dt.datetime.now(JST).date()
    start = dt.date.fromisoformat(a.start)
    todo = [("K", d) for d in missing("K", start, today - dt.timedelta(days=1))] + \
           [("B", d) for d in missing("B", start, today)]
    todo.sort(key=lambda x: (x[1], x[0]))
    print(f"backfill: 抜け {len(todo)} 件（最大 {a.max_files} 件取る）", flush=True)
    res = []
    for i, (k, d) in enumerate(todo[:a.max_files]):
        if i: time.sleep(a.gap)
        r = get(k, d); res.append(r)
        print(r, flush=True)
        if r["http"] in ("403", "429"):   # 断られたらその場で止める（取り直さない）
            print("backfill: 公式に断られたので止めます", flush=True); break
    left = {k: [str(d) for d in missing(k, start, today - dt.timedelta(days=1) if k == "K" else today)] for k in "KB"}
    rec = dict(at=dt.datetime.now(JST).isoformat(timespec="seconds"), start=str(start),
               fetched=[r for r in res if r["status"] == "ok"], failed=[r for r in res if r["status"] != "ok"],
               still_missing=left)
    os.makedirs(f"{ROOT}/ops", exist_ok=True)
    json.dump(rec, open(f"{ROOT}/ops/backfill_raw.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(dict(ok=len(rec["fetched"]), fail=len(rec["failed"]), still_missing=left), ensure_ascii=False))

if __name__ == "__main__":
    main()
