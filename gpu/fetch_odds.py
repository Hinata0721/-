"""Download 3連単 closing odds (締切時オッズ) for the candidate races (work/lab_odds_candidates.csv) with production's own
downloader (scrape_official.fetch): one request at a time, >= 3 s apart, backs off on errors, and on HTTP 403/429 waits,
checks once, and stops for good if still refused. Already-saved pages (cache/) are never fetched again, so it can resume.
Days are visited in a shuffled order so partial results cover the validation and test periods evenly.
Parsed odds go to work/lab_odds.jsonl (one line per race)."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
ROOT = os.environ["YOSO_ROOT"]; sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import scrape_official as S

c = pd.read_csv(os.path.join(ROOT, "work", os.environ.get("CANDS", "lab_odds_candidates.csv")))
days = np.array(sorted(set(c.date.astype(str))), dtype=object); np.random.default_rng(0).shuffle(days)
assert len(set(days)) == len(days) == c.date.nunique()
c = c.set_index("date").loc[days].reset_index()
assert len(c) == len(pd.read_csv(os.path.join(ROOT, "work", os.environ.get("CANDS", "lab_odds_candidates.csv"))))
outp = os.path.join(ROOT, "work", "lab_odds.jsonl")
done = set()
if os.path.exists(outp):
    for l in open(outp, encoding="utf-8"):
        r = json.loads(l); done.add((r["date"], r["jcd"], r["rno"]))
todo = [x for x in c.itertuples(index=False) if (x.date, int(x.jcd), int(x.rno)) not in done]
print(f"{len(c)} candidates, {len(done)} already parsed, {len(todo)} to go", flush=True)
t0 = time.time(); n = [0, 0]

def one(x):
    if S.REFUSED["state"] == "stopped": return None
    h = S.fetch("odds3t", x.date.replace("-", ""), int(x.jcd), int(x.rno))
    if not h: n[1] += 1; return None
    o, lab = S.parse_odds3t(h)
    return dict(date=x.date, jcd=int(x.jcd), rno=int(x.rno), label=lab, odds=o)

with open(outp, "a", encoding="utf-8") as f, ThreadPoolExecutor(3) as ex:
    for r in ex.map(one, todo):
        if r:
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); n[0] += 1
            if n[0] % 200 == 0:
                f.flush(); el = time.time() - t0
                print(f"{time.strftime('%H:%M')} parsed {n[0]}/{len(todo)} failed {n[1]}  ~{(len(todo)-n[0])*el/n[0]/3600:.1f} h left", flush=True)
        if S.REFUSED["state"] == "stopped":
            print(f"STOPPED: the site refused access (HTTP {S.REFUSED['code']}); not retrying.", flush=True); break
print(f"done: parsed {n[0]}, failed {n[1]}, {(time.time()-t0)/3600:.1f} h", flush=True)
