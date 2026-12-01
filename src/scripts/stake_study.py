import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""Compare how to split the budget (2,400 yen) across the 12 tickets. Same races, same tickets; only amounts change.
Odds are the official 締切時オッズ (the only odds kept for past races), so odds-based schemes are slightly optimistic."""
import json, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, ROOT + "/src/scripts")
from model import PERMS
from scrape_official import fetch, parse_odds3t
W = ROOT + "/work"
BUDGET = 2400

def amounts(p, o, scheme):
    p = np.asarray(p, float); o = np.asarray([x if x else np.nan for x in o], float)
    if scheme == "均等": w = np.ones_like(p)
    elif scheme == "確率比例（現状）": w = p
    elif scheme == "払戻をそろえる（1/オッズ比例）": w = np.where(np.isnan(o), 0, 1 / o)
    elif scheme == "期待値比例（確率×オッズ）": w = np.where(np.isnan(o), 0, p * o)
    elif scheme == "確率×√オッズ": w = np.where(np.isnan(o), 0, p * np.sqrt(o))
    else: raise ValueError(scheme)
    if w.sum() <= 0: return np.zeros_like(p)
    return np.maximum(100, np.round(BUDGET * w / w.sum() / 100) * 100)

SCHEMES = ["均等", "確率比例（現状）", "払戻をそろえる（1/オッズ比例）", "期待値比例（確率×オッズ）", "確率×√オッズ"]

def study(tag):
    out = {}
    for nm in ("valid", "test"):
        bt = pd.read_parquet(f"{W}/bt_{tag}_{nm}.parquet")
        r = pd.read_pickle(f"{W}/races_{nm}_{tag}.pkl").set_index(["date", "jcd", "rno"])
        res = {s: [0.0, 0.0, 0] for s in SCHEMES}
        for _, x in bt.iterrows():
            rr = r.loc[(x.date, x.jcd, x.rno)]
            cum = np.array(rr.cum); p = np.diff(np.concatenate([[0], cum]))[:12]
            combos = ["%d-%d-%d" % tuple(PERMS[i] + 1) for i in rr.order[:12]]
            o, _ = parse_odds3t(fetch("odds3t", x.date.strftime("%Y%m%d"), int(x.jcd), int(x.rno)))
            od = [o.get(c) for c in combos]
            for s in SCHEMES:
                a = amounts(p, od, s)
                res[s][0] += a.sum()
                for c, aa in zip(combos, a):
                    if c == x.tri: res[s][1] += aa / 100 * x.tri_pay; res[s][2] += 1
        out[nm] = {s: dict(invest=v[0], ret=v[1], roi=v[1] / v[0] if v[0] else None, hits=v[2], races=len(bt)) for s, v in res.items()}
        for s, v in out[nm].items():
            print(nm, s, f"回収率 {v['roi']*100:.1f}%  的中 {v['hits']}/{v['races']}")
    json.dump(out, open(f"{W}/stake_study_{tag}.json", "w"), ensure_ascii=False, indent=1)
    return out

if __name__ == "__main__":
    study(sys.argv[1])
