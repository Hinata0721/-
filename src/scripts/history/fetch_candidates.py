import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
import json, sys, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ROOT + "/src/scripts")
from scrape_official import fetch

THR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.688
jobs = []
for nm in ["valid", "test"]:
    r = pd.read_pickle(ROOT + f"/work/races_{nm}.pkl")
    c = np.array([x[11] for x in r.cum])
    sel = r[c >= THR]
    for _, x in sel.iterrows():
        hd = x["date"].strftime("%Y%m%d")
        for kind in ("beforeinfo", "odds3t"):
            jobs.append((kind, hd, int(x["jcd"]), int(x["rno"])))
print(len(jobs), flush=True)
def go(j):
    return fetch(*j) is not None
with ThreadPoolExecutor(24) as ex:
    res = list(ex.map(go, jobs))
print("ok", sum(res), "fail", len(res) - sum(res))
