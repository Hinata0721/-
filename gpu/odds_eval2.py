"""Odds-aware ticket choice and staking, rules chosen on 2023-01..2025-12, scored once on 2026-01..11-30.

Predictions (all out-of-sample for the period they cover; history network only, the same recipe throughout):
  2023-01..2025-06  walk-forward: per half-year, trained only on earlier races (work/lab_preds/preds_wf_*.npz)
  2025-07..2026-11  trained on races up to 2025-06 (30 seeds, preds_hist_h15*.npz)
Odds: CLOSING odds (締切時オッズ). Official pages where downloaded (work/lab_odds.jsonl), otherwise the public repo
lamrongol/BoatraceOdds (work/lab_odds_ext.jsonl; matched the official pages exactly on every race checked).
A live bettor does not see closing odds, so every rule that drops tickets by odds (ev_min > 0) is an UPPER BOUND;
staking by odds (stake=pay) is mildly optimistic too. Equal stakes without odds (stake=eq, ev_min=0) need no odds.
Payout = official trifecta payout. Rule grid as in odds_eval.py."""
import glob, itertools, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

SEL = ("2023-01-01", "2025-12-31"); TEST = (H.TEST[0], os.environ.get("TEST_TO", H.TEST[1])); lp = os.path.join(H.W, "lab_preds")
def npz(p):
    z = np.load(p); return (pd.DataFrame({"date": pd.to_datetime(z["date"].astype(str)), "jcd": z["jcd"].astype(int), "rno": z["rno"].astype(int)}),
                            np.log(np.clip(z["C"].astype(np.float64), 1e-12, 1)))
parts = []
for p in sorted(glob.glob(f"{lp}/preds_wf_*.npz")):
    k, L = npz(p); parts.append((k, L))
k1, L1 = npz(f"{lp}/preds_hist_h15.npz"); k2, L2 = npz(f"{lp}/preds_hist_h15_s4_30.npz"); assert (k1.values == k2.values).all()
L = (3 * L1 + 27 * L2) / 30; parts.append((k1, L))
keys = pd.concat([k for k, _ in parts], ignore_index=True); L = np.concatenate([l for _, l in parts])
C = np.exp(L - L.max(1, keepdims=True)); C /= C.sum(1, keepdims=True)
assert not keys.duplicated().any()

# race table over the whole span: actual order, payout, local eligibility (same rules as harness.race_table)
kr = pd.read_parquet(f"{H.W}/k_races.parquet", columns=["date", "jcd", "rno", "tri", "tri_pay"]); kr["date"] = pd.to_datetime(kr.date)
kr["ci"] = kr.tri.map({s: n for n, s in enumerate(H.PERM_STR)}).fillna(-1).astype(int)
f = pd.read_parquet(f"{H.W}/features.parquet", columns=["date", "jcd", "rno", "lane", "motor_2", "rc_n", "wind", "ex_time"])
f = f[(f.date >= SEL[0]) & (f.date <= TEST[1])]; g = f.groupby(["date", "jcd", "rno"])
el = pd.DataFrame({"n": g.size(), "ex": g.ex_time.count(), "m0": g.motor_2.min().fillna(0) <= 0, "rc0": g.rc_n.min().fillna(0) <= 0,
                   "wind": g.wind.max()}).reset_index()
el["eligible"] = (el.n == 6) & (el.ex == 6) & ~el.m0 & ~el.rc0 & (el.wind.fillna(0) <= 4)
d = keys.merge(el[["date", "jcd", "rno", "eligible"]], on=["date", "jcd", "rno"], how="left").merge(kr[["date", "jcd", "rno", "ci", "tri_pay"]], on=["date", "jcd", "rno"], how="left")

od = {}
for fn, src in (("lab_odds_ext.jsonl", "ext"), ("lab_odds.jsonl", "official")):     # official overrides the repo
    for l in open(os.path.join(H.W, fn), encoding="utf-8"):
        r = json.loads(l)
        if len(r["odds"]) >= 100: od[(r["date"], int(r["jcd"]), int(r["rno"]))] = r["odds"]
kk = list(zip(d.date.dt.strftime("%Y-%m-%d"), d.jcd, d.rno))
has = np.array([k in od for k in kk]) & d.eligible.fillna(False).values & (d.ci.fillna(-1).values >= 0)
ix = np.where(has)[0]; d = d.iloc[ix].reset_index(drop=True); C = C[ix]
O = np.array([[od[kk[i]].get(s) or np.nan for s in H.PERM_STR] for i in ix], float)
ci = d.ci.values.astype(int); pay = d.tri_pay.values
isS = (d.date <= SEL[1]).values; isT = ((d.date >= TEST[0]) & (d.date <= TEST[1])).values
nd = {"sel": d.date[isS].nunique(), "test": d.date[isT].nunique()}
print(f"races with odds and predictions: choose {isS.sum()} ({nd['sel']} days), test {isT.sum()} ({nd['test']} days)")

o = np.argsort(-C, 1); Ps = np.take_along_axis(C, o, 1); Os = np.take_along_axis(O, o, 1); cum = np.cumsum(Ps, 1)
win = o == ci[:, None]; EV = Ps * Os; col = np.arange(120)[None, :]
def evaluate(q, km, v, stake, m, nm):
    K = (cum < q).sum(1) + 1
    buy = (col < K[:, None]) & (K[:, None] <= km) & np.isfinite(Os)
    if v > 0: buy &= EV >= v
    nb = buy.sum(1); bet = m & (nb > 0)
    if stake == "eq": W = buy * 100.0
    else:
        w = np.where(buy, (1 / Os) if stake == "pay" else Ps, 0); B = 300.0 * nb
        W = np.where(buy, np.maximum(100, np.round(B[:, None] * w / np.maximum(w.sum(1, keepdims=True), 1e-12) / 100) * 100), 0)
    hw = (W * win).sum(1); inv = W[bet].sum()
    return dict(n_day=bet.sum() / nd[nm], hit=float((hw[bet] > 0).mean()) if bet.any() else 0.0,
                roi=float((hw[bet] / 100 * pay[bet]).sum() / max(inv, 1)), tickets=float(nb[bet].mean()) if bet.any() else 0.0)

GRID = list(itertools.product(np.round(np.arange(0.60, 0.951, 0.02), 2), (6, 8, 10, 13, 16, 20, 25, 30), (0, 0.6, 0.8, 1.0, 1.2), ("eq", "pay", "prob")))
grid = [(gg, evaluate(*gg, isS, "sel")) for gg in GRID]
rows = []
for label, pool in (("no odds (equal stakes)", [x for x in grid if x[0][2] == 0 and x[0][3] == "eq"]),
                    ("odds for stakes only", [x for x in grid if x[0][2] == 0]),
                    ("odds filter + stakes (UPPER BOUND)", grid)):
    for lim in (0.88, 0.85, 0.80, 0.0):
        cand = [x for x in pool if abs(x[1]["n_day"] - 18) <= 1.8 and x[1]["hit"] >= lim]
        if not cand: continue
        gg, r = max(cand, key=lambda x: x[1]["roi"]); t = evaluate(*gg, isT, "test")
        rows.append(dict(odds_use=label, hit_at_least=lim, q=gg[0], kmax=gg[1], ev_min=gg[2], stake=gg[3],
                         choose_day=round(r["n_day"], 1), choose_hit=round(r["hit"], 4), choose_roi=round(r["roi"], 4),
                         test_day=round(t["n_day"], 1), test_tickets=round(t["tickets"], 1), test_hit=round(t["hit"], 4), test_roi=round(t["roi"], 4)))
pd.set_option("display.width", 260)
out = pd.DataFrame(rows); print(out.to_string(index=False)); out.to_csv(os.path.join(H.W, "lab_odds_eval2.csv"), index=False)
