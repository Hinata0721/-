"""Odds-aware ticket choice and staking on top of variable ticket counts. Uses CLOSING odds (締切時オッズ, the final odds
after betting closed), which a live bettor does not know when buying: anything that filters tickets by odds is therefore
an optimistic upper bound. Payout uses the official trifecta payout.

Rule = (q, kmax, v, stake):
  tickets: the smallest set of orders reaching total probability q (race skipped if more than kmax),
           then drop tickets whose expected value p * odds < v (v = 0 keeps all)
  stake:   eq   = 100 yen each
           pay  = production's rule: money in proportion to 1/odds so any hit pays about the same
                  (budget 300 yen x tickets, rounded to 100 yen, at least 100)
           prob = money in proportion to the model probability (same budget and rounding)
Chosen on the validation period (2025-07..12), scored once on the test period (2026-01..11), only races with odds.
Usage: python gpu/odds_eval.py [model ...]   (default: HIST+gbm and PROD)"""
import glob, json, os, sys, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

races = H.race_table(); res = os.path.join(H.W, "mixres"); lp = os.path.join(H.W, "lab_preds")
kg, Cg = H.load_npz_list(sorted(glob.glob(f"{res}/preds_gbm_rate_p*.npz")))
kn, Cn = H.load_npz_list(sorted(glob.glob(f"{res}/preds_nn_emb_p*.npz")))
def wavg(items):
    L = sum(n * np.log(np.clip(H.load_npz_list([f"{lp}/preds_{t}.npz"])[1], 1e-12, 1)) for t, n in items) / sum(n for _, n in items)
    C = np.exp(L - L.max(1, keepdims=True)); return C / C.sum(1, keepdims=True)
MODELS = {"HIST+gbm": H.blend(wavg([("hist_h15", 3), ("hist_h15_s4_30", 27)]), Cg, 0.6), "PROD": H.blend(Cn, Cg)}

od = {}
for l in open(os.path.join(H.W, "lab_odds.jsonl"), encoding="utf-8"):
    r = json.loads(l)
    if len(r["odds"]) >= 100: od[(r["date"], r["jcd"], r["rno"])] = r["odds"]
d = kg.merge(races, on=["date", "jcd", "rno"], how="left")
key = list(zip(d.date.dt.strftime("%Y-%m-%d"), d.jcd.astype(int), d.rno.astype(int)))
has = np.array([k in od for k in key]) & d.eligible.fillna(False).values & (d.ci.fillna(-1).values >= 0)
ix = np.where(has)[0]
O = np.array([[od[key[i]].get(s) or np.nan for s in H.PERM_STR] for i in ix], dtype=float)   # (n,120) closing odds
ci = d.ci.values[ix].astype(int); pay = d.tri_pay.values[ix]
isv = (d.date.values[ix] <= np.datetime64(H.VALID[1])); ist = ~isv
dates = d.date.values[ix]; ndays = {"valid": len(np.unique(dates[isv])), "test": len(np.unique(dates[ist]))}
print(f"races with odds: valid {isv.sum()} on {ndays['valid']} days, test {ist.sum()} on {ndays['test']} days")

def evaluate(C, q, km, v, stake, m):
    P = C[ix]; o = np.argsort(-P, 1); Ps = np.take_along_axis(P, o, 1); Os = np.take_along_axis(O, o, 1)
    K = (np.cumsum(Ps, 1) < q).sum(1) + 1
    col = np.arange(120)[None, :]
    buy = (col < K[:, None]) & (K[:, None] <= km) & np.isfinite(Os)
    if v > 0: buy &= Ps * Os >= v
    nb = buy.sum(1); bet = m & (nb > 0)
    if stake == "eq": W = buy * 100.0
    else:
        w = np.where(buy, (1 / Os) if stake == "pay" else Ps, 0); B = 300.0 * nb
        W = np.where(buy, np.maximum(100, np.round(B[:, None] * w / np.maximum(w.sum(1, keepdims=True), 1e-12) / 100) * 100), 0)
    win = o == ci[:, None]; hitw = (W * win).sum(1)
    inv = W[bet].sum(); ret = (hitw[bet] / 100 * pay[bet]).sum()
    nm = "valid" if m is isv else "test"
    return dict(n_day=bet.sum() / ndays[nm], hit=float((hitw[bet] > 0).mean()) if bet.any() else 0, roi=ret / max(inv, 1),
                tickets=float(nb[bet].mean()) if bet.any() else 0)

GRID = list(itertools.product(np.round(np.arange(0.60, 0.951, 0.02), 2), (6, 8, 10, 13, 16, 20, 25, 30), (0, 0.6, 0.8, 1.0, 1.2), ("eq", "pay", "prob")))
rows = []
for name in (sys.argv[1:] or MODELS):
    C = MODELS[name]
    grid = [(g, evaluate(C, *g, isv)) for g in GRID]
    base = [(g, r) for g, r in grid if g[2] == 0 and g[3] == "eq"]
    for goal, pool in (("equal stakes, no odds use (reference)", base), ("with odds", grid)):
        for lim in (0.88, 0.85, 0.80, 0.0):
            cand = [(g, r) for g, r in pool if abs(r["n_day"] - 18) <= 1.8 and r["hit"] >= lim]
            if not cand: continue
            g, r = max(cand, key=lambda t: t[1]["roi"]); t = evaluate(C, *g, ist)
            rows.append(dict(model=name, rule=goal, hit_at_least=lim, q=g[0], kmax=g[1], ev_min=g[2], stake=g[3],
                             valid_day=round(r["n_day"], 1), valid_hit=round(r["hit"], 4), valid_roi=round(r["roi"], 4),
                             test_day=round(t["n_day"], 1), test_tickets=round(t["tickets"], 1), test_hit=round(t["hit"], 4), test_roi=round(t["roi"], 4)))
pd.set_option("display.width", 250)
out = pd.DataFrame(rows); print(out.to_string(index=False)); out.to_csv(os.path.join(H.W, "lab_odds_eval.csv"), index=False)
