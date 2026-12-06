"""過去の直前情報（展示進入・展示ST・展示タイム・チルト・プロペラ・部品交換・直前の水面気象）を公式サイトから少しずつ集める（2026-12-06〜、分析用）。

- 対象：data/results_all_races.csv.gz にある FROM〜TO のレース（新しい日から古い日へ）。
- 公式の利用規約は「大量のアクセス」を禁じているので、夜（予想の更新が止まっている時間）だけ、
  1回の実行で MAX_PAGES 件（既定1,600＝本番の1日分くらい）か MAX_MIN 分まで。アクセスは scrape_official の決まりどおり
  3秒以上あけて1件ずつ、403・429 を返されたら取り直さずに止める（回り込まない）。
- 保存は読み取った値だけ（公式ページそのものは保存しない）：data/beforeinfo_hist/YYYY-MM.jsonl.gz、
  進み具合は data/beforeinfo_hist/state.json。予想・表示・購入には使わない。
"""
import gzip, json, os, sys, time, datetime as dt
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("FETCH_TRIES", "2")
import pandas as pd
import scrape_official as SO
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
OUT = f"{ROOT}/data/beforeinfo_hist"
FROM = os.environ.get("BI_FROM", "2026-06-01"); TO = os.environ.get("BI_TO", "2026-11-30")
MAX_PAGES = int(os.environ.get("MAX_PAGES", "1600")); MAX_MIN = float(os.environ.get("MAX_MIN", "85"))
MAX_FAIL = 2   # 取れないレース（中止・ページなし）は2回までで諦める

def load(fn):
    if not os.path.exists(fn): return []
    return [json.loads(l) for l in gzip.open(fn, "rt", encoding="utf-8")]

def main():
    os.makedirs(OUT, exist_ok=True)
    stf = f"{OUT}/state.json"; st = json.load(open(stf)) if os.path.exists(stf) else {"fail": {}, "runs": []}
    res = pd.read_csv(f"{ROOT}/data/results_all_races.csv.gz", usecols=["date", "jcd", "rno"])
    res = res[(res.date >= FROM) & (res.date <= TO)].drop_duplicates().sort_values(["date", "jcd", "rno"], ascending=[False, True, True])
    done = set()
    for m in sorted({d[:7] for d in res.date}):
        for r in load(f"{OUT}/{m}.jsonl.gz"): done.add((r["day"], r["jcd"], r["rno"]))
    todo = [(d, int(j), int(r)) for d, j, r in res.itertuples(index=False)
            if (d, int(j), int(r)) not in done and st["fail"].get(f"{d}:{int(j)}:{int(r)}", 0) < MAX_FAIL]
    print(f"対象 {len(res)} 件、集め済み {len(done)} 件、残り {len(todo)} 件", flush=True)
    t0 = time.time(); new = {}; n = ok = 0
    for d, j, r in todo:
        if n >= MAX_PAGES or (time.time() - t0) / 60 > MAX_MIN: break
        if SO.REFUSED["state"] == "stopped": print("公式サイトに断られたので、この回はここで止めます", flush=True); break
        n += 1
        h = SO.fetch("beforeinfo", d.replace("-", ""), j, r, use_cache=False)
        if not h:
            k = f"{d}:{j}:{r}"; st["fail"][k] = st["fail"].get(k, 0) + 1; continue
        try: b = SO.parse_beforeinfo(h)
        except Exception as e:
            k = f"{d}:{j}:{r}"; st["fail"][k] = st["fail"].get(k, 0) + 1; print("読み取り失敗", k, e); continue
        boats = {l: {x: v.get(x) for x in ("ex_time", "tilt", "propeller", "parts")} for l, v in (b.get("boats") or {}).items()}
        sts = {l: {"course": v.get("course"), "st": v.get("st")} for l, v in (b.get("st") or {}).items()}
        if len(boats) < 6 and not sts:
            k = f"{d}:{j}:{r}"; st["fail"][k] = st["fail"].get(k, 0) + 1; continue
        new.setdefault(d[:7], []).append(dict(day=d, jcd=j, rno=r, boats=boats, st=sts, weather=b.get("weather") or {}))
        ok += 1
    for m, rows in new.items():
        fn = f"{OUT}/{m}.jsonl.gz"; allr = load(fn) + rows; allr.sort(key=lambda x: (x["day"], x["jcd"], x["rno"]))
        with gzip.open(fn, "wt", encoding="utf-8") as f:
            for x in allr: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    acc = SO.access_summary()
    st["runs"] = (st["runs"] + [dict(at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), pages=n, ok=ok,
                                     minutes=round((time.time() - t0) / 60, 1), left=len(todo) - ok, **acc)])[-60:]
    json.dump(st, open(stf, "w"), ensure_ascii=False, indent=0)
    print(json.dumps(st["runs"][-1], ensure_ascii=False))

if __name__ == "__main__":
    main()
