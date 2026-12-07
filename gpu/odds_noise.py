"""Buy-time vs closing odds, from production's snapshots (snapshots/2026/12/*.jsonl.gz: time of capture + deadline + 3連単 odds)
paired with the closing odds downloaded from boatrace.jp. Measures log(buy-time / closing) per ticket by odds level and by
minutes before the deadline, and saves the noise table used to degrade closing odds (work/lab_odds_noise.json)."""
import glob, gzip, json, os
import numpy as np, pandas as pd
ROOT = os.environ["YOSO_ROOT"]; W = os.path.join(ROOT, "work")
close = {}
for l in open(f"{W}/lab_odds.jsonl", encoding="utf-8"):
    r = json.loads(l); close[(r["date"], int(r["jcd"]), int(r["rno"]))] = r["odds"]
rows = []
for fn in sorted(glob.glob(os.path.join(ROOT, "snapshots", "2026", "12", "*.jsonl.gz"))):
    for l in gzip.open(fn, "rt", encoding="utf-8"):
        try: s = json.loads(l)
        except Exception: continue
        k = (s["day"], int(s["jcd"]), int(s["rno"])); o = s.get("odds3t") or {}
        if k not in close or len(o) < 100 or not s.get("deadline") or not s.get("at"): continue
        h1, m1 = map(int, s["at"].split(":")); h2, m2 = map(int, s["deadline"].split(":")); mins = (h2 * 60 + m2) - (h1 * 60 + m1)
        for c, v in o.items():
            cv = close[k].get(c)
            if v and cv: rows.append((k, mins, float(cv), np.log(float(v) / float(cv))))
d = pd.DataFrame(rows, columns=["race", "mins", "close", "lr"])
print(f"pairs: {len(d)} tickets, {d.race.nunique()} races, minutes before deadline median {d.mins.median():.0f} (range {d.mins.min()}..{d.mins.max()})")
d["odds_bin"] = pd.cut(d.close, [0, 5, 10, 20, 50, 100, 300, 1e9]); d["min_bin"] = pd.cut(d.mins, [-60, 2, 5, 10, 20, 60, 600])
f = lambda g: pd.Series(dict(n=len(g), mean=g.lr.mean(), sd=g.lr.std(), p10=g.lr.quantile(.1), p90=g.lr.quantile(.9)))
print("log(buy-time/closing) by closing-odds level:"); print(d.groupby("odds_bin", observed=True).apply(f).round(3).to_string())
print("by minutes before deadline:"); print(d.groupby("min_bin", observed=True).apply(f).round(3).to_string())
# noise table for degrading: snapshots 3..20 minutes before the deadline (the realistic buying window)
w = d[(d.mins >= 3) & (d.mins <= 20)]
tab = w.groupby("odds_bin", observed=True).lr.agg(["mean", "std"])
json.dump(dict(edges=[0, 5, 10, 20, 50, 100, 300, 1e9], mean=tab["mean"].round(4).tolist(), sd=tab["std"].round(4).tolist(), n=len(w), races=int(w.race.nunique())),
          open(f"{W}/lab_odds_noise.json", "w"), indent=1)
print("saved noise table (3-20 min before deadline):", json.load(open(f"{W}/lab_odds_noise.json")))
