"""Convert 3連単 odds from the public, unofficial repo lamrongol/BoatraceOdds (MIT; ext/boatraceodds, read only) into
work/lab_odds_ext.jsonl, same format as the official-page download (work/lab_odds.jsonl). The repo collects odds about every
30 minutes and the files for past days hold the final (closing) odds; it does not guarantee accuracy, so this script also
compares it with the official pages already downloaded (cache/odds3t_*.html) and with the official payouts.
Usage: python gpu/import_ext_odds.py 2023 2024 2025 2026"""
import glob, json, os, sys
import numpy as np, pandas as pd
ROOT = os.environ["YOSO_ROOT"]; sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
EXT = os.path.join(ROOT, "ext", "boatraceodds", "docs", "v3")
years = sys.argv[1:] or ["2023", "2024", "2025", "2026"]
out = os.path.join(ROOT, "work", "lab_odds_ext.jsonl"); n = 0; days = 0
with open(out, "w", encoding="utf-8") as f:
    for y in years:
        for fn in sorted(glob.glob(f"{EXT}/{y}/{y}????.json")):
            days += 1
            for r in json.load(open(fn, encoding="utf-8")).get("odds", []):
                t = r.get("trifecta_odds") or {}
                o = {f"{a}-{b}-{c}": float(v) for a, bb in t.items() for b, cc in bb.items() for c, v in cc.items() if v not in (None, "")}
                if len(o) < 100: continue
                f.write(json.dumps(dict(date=r["date"], jcd=int(r["stadium_number"]), rno=int(r["number"]), label="ext:lamrongol", odds=o)) + "\n"); n += 1
print(f"converted {n} races from {days} day files ({', '.join(years)}) -> {out}")

# --- checks ---
ext = {}
for l in open(out, encoding="utf-8"):
    r = json.loads(l); ext[(r["date"], r["jcd"], r["rno"])] = r["odds"]
import scrape_official as S
cmp = []
for fn in glob.glob(os.path.join(ROOT, "cache", "odds3t_*.html")):
    _, hd, j, rn = os.path.basename(fn)[:-5].split("_"); k = (f"{hd[:4]}-{hd[4:6]}-{hd[6:]}", int(j), int(rn))
    if k not in ext: continue
    o, _ = S.parse_odds3t(open(fn, encoding="utf-8").read())
    common = [c for c in o if c in ext[k] and o[c] and ext[k][c]]
    if not common: continue
    rel = np.array([abs(ext[k][c] / o[c] - 1) for c in common])
    cmp.append(dict(n=len(common), same=float((rel < 0.005).mean()), max_rel=float(rel.max())))
if cmp:
    c = pd.DataFrame(cmp)
    print(f"vs official pages: {len(c)} races; share of the 120 odds identical {c.same.mean():.4f}; races with every odds identical "
          f"{(c.same == 1).mean():.4f}; worst difference {c.max_rel.max():.3f}")
kr = pd.read_parquet(os.path.join(ROOT, "work", "k_races.parquet"), columns=["date", "jcd", "rno", "tri", "tri_pay"])
kr = kr[kr.date.astype(str) >= f"{min(years)}-01-01"]
hit = [(ext[(str(x.date), int(x.jcd), int(x.rno))].get(x.tri), x.tri_pay) for x in kr.itertuples() if (str(x.date), int(x.jcd), int(x.rno)) in ext and isinstance(x.tri, str)]
a = np.array([(o, p) for o, p in hit if o and p and p > 0], float)
print(f"official results covered: {len(hit)}/{len(kr)} races ({len(hit)/len(kr):.3f}); winning order's odds x100 within 2% of the official payout: "
      f"{np.mean(np.abs(a[:, 0] * 100 / a[:, 1] - 1) < 0.02):.3f} of {len(a)}")
by = kr.assign(cov=[(str(x.date), int(x.jcd), int(x.rno)) in ext for x in kr.itertuples()])
print(by.groupby(by.date.astype(str).str[:4])["cov"].mean().round(3).to_dict())
