"""Odds as an input, protected against the closing-odds trap.
Market probability of each 3連単 order = normalised 1/odds, where the odds are CLOSING odds made to look like buy-time odds:
  log(buy) = log(close) + mean(bin) + sd(bin) * noise     (bins by odds level, measured from 672 snapshot races, 3-20 min
  before the deadline: work/lab_odds_noise.json). A fresh random draw per ticket; the test uses a different seed.
Combined probability  C' ∝ C_model^a * M_market^b, (a, b) fitted on 2023-01..2025-12 by log-likelihood
(model = history network, walk-forward for 2023-01..2025-06), scored once on 2026-01-01..2026-10-18 (every race has odds there).
Also shown: the same with raw closing odds (UPPER BOUND, not achievable live) and the market alone.
Scored as 3連単 13 tickets, variable tickets, and win + quinella, at ~18 races/day with rules chosen on the selection years."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

SEL = ("2023-01-01", "2025-12-31"); TEST = ("2026-01-01", "2026-10-18"); lp = os.path.join(H.W, "lab_preds")
def npz(p):
    z = np.load(p); return (pd.DataFrame({"date": pd.to_datetime(z["date"].astype(str)), "jcd": z["jcd"].astype(int), "rno": z["rno"].astype(int)}),
                            np.log(np.clip(z["C"].astype(np.float64), 1e-12, 1)))
parts = [npz(p) for p in sorted(glob.glob(f"{lp}/preds_wf_*.npz"))]
k1, L1 = npz(f"{lp}/preds_hist_h15.npz"); _, L2 = npz(f"{lp}/preds_hist_h15_s4_30.npz"); parts.append((k1, (3 * L1 + 27 * L2) / 30))
keys = pd.concat([k for k, _ in parts], ignore_index=True); LM = np.concatenate([l for _, l in parts])
kr = pd.read_parquet(f"{H.W}/k_races.parquet", columns=["date", "jcd", "rno", "tri", "tri_pay", "qui", "qui_pay", "tan", "tan_pay"]); kr["date"] = pd.to_datetime(kr.date)
kr["ci"] = kr.tri.map({s: n for n, s in enumerate(H.PERM_STR)}).fillna(-1).astype(int)
f = pd.read_parquet(f"{H.W}/features.parquet", columns=["date", "jcd", "rno", "lane", "motor_2", "rc_n", "wind", "ex_time"])
f = f[(f.date >= SEL[0]) & (f.date <= TEST[1])]; g = f.groupby(["date", "jcd", "rno"])
el = pd.DataFrame({"n": g.size(), "ex": g.ex_time.count(), "m0": g.motor_2.min().fillna(0) <= 0, "rc0": g.rc_n.min().fillna(0) <= 0, "wind": g.wind.max()}).reset_index()
el["eligible"] = (el.n == 6) & (el.ex == 6) & ~el.m0 & ~el.rc0 & (el.wind.fillna(0) <= 4)
d = keys.merge(el[["date", "jcd", "rno", "eligible"]], on=["date", "jcd", "rno"], how="left").merge(kr, on=["date", "jcd", "rno"], how="left")
od = {}
for fn in ("lab_odds_ext.jsonl", "lab_odds.jsonl"):
    for l in open(os.path.join(H.W, fn), encoding="utf-8"):
        r = json.loads(l)
        if len(r["odds"]) >= 100: od[(r["date"], int(r["jcd"]), int(r["rno"]))] = r["odds"]
kk = list(zip(d.date.dt.strftime("%Y-%m-%d"), d.jcd, d.rno))
inT = ((d.date >= TEST[0]) & (d.date <= TEST[1])).values; inS = ((d.date >= SEL[0]) & (d.date <= SEL[1])).values
keep = np.array([k in od for k in kk]) & d.eligible.fillna(False).values & (d.ci.fillna(-1).values >= 0) & (inT | inS)
ix = np.where(keep)[0]; d = d.iloc[ix].reset_index(drop=True); LM = LM[ix]; kk = [kk[i] for i in ix]
O = np.array([[od[k].get(s) or np.nan for s in H.PERM_STR] for k in kk], float)
O = np.where(np.isfinite(O), O, np.nanmax(O, 1, keepdims=True))           # missing order -> treat as the longest shot
isS = (d.date <= SEL[1]).values; isT = ~isS; ci = d.ci.values.astype(int)
print(f"races: choose {isS.sum()}, test {isT.sum()}")
nz = json.load(open(os.path.join(H.W, "lab_odds_noise.json"))); edges = np.array(nz["edges"]); mu = np.array(nz["mean"]); sd = np.array(nz["sd"])
def degrade(O, seed):
    b = np.clip(np.searchsorted(edges, O, side="right") - 1, 0, len(mu) - 1)
    return np.exp(np.log(O) + mu[b] + sd[b] * np.random.default_rng(seed).standard_normal(O.shape))
def market(O):
    q = 1 / O; return np.log(q / q.sum(1, keepdims=True))
LMm = LM - np.log(np.exp(LM).sum(1, keepdims=True))
variants = {"model only (no odds)": None, "model + buy-time-like odds (honest)": "noisy", "model + closing odds (UPPER BOUND)": "close"}
out, CS = [], {}
for name, kind in variants.items():
    if kind is None: C = np.exp(LMm); w = (1.0, 0.0)
    else:
        LK_S = market(degrade(O, 1) if kind == "noisy" else O); LK_T = market(degrade(O, 2) if kind == "noisy" else O)
        LK = np.where(isS[:, None], LK_S, LK_T)
        def nll(w, m):
            S = w[0] * LMm[m] + w[1] * LK[m]; S -= S.max(1, keepdims=True)
            return -(S[np.arange(m.sum()), ci[m]] - np.log(np.exp(S).sum(1))).mean()
        w = minimize(lambda w: nll(w, isS), [1.0, 0.2], bounds=[(0, 3), (0, 3)]).x
        S = w[0] * LMm + w[1] * LK; S -= S.max(1, keepdims=True); C = np.exp(S); C /= C.sum(1, keepdims=True)
    CS[name] = C
    ll = lambda m: float(np.log(np.clip(C[m, ci[m]], 1e-12, 1)).mean())
    out.append(dict(variant=name, weight_model=round(w[0], 3), weight_market=round(w[1], 3), choose_ll=round(ll(isS), 4), test_ll=round(ll(isT), 4)))
print(pd.DataFrame(out).to_string(index=False))

nd = {"S": d.date[isS].nunique(), "T": d.date[isT].nunique()}; P = H.PERMS
tp = np.nan_to_num(d.tan_pay.values.astype(float)); qp = np.nan_to_num(d.qui_pay.values.astype(float)); pay = np.nan_to_num(d.tri_pay.values.astype(float))
def grp(C, labels):
    lab = sorted(set(labels)); ixl = {l: n for n, l in enumerate(lab)}; M = np.zeros((120, len(lab)))
    for n, l in enumerate(labels): M[n, ixl[l]] = 1
    return C @ M, np.array(lab)
def rk(Pt, labs, actual):
    o = np.argsort(-Pt, 1); act = np.array([np.where(labs == a)[0][0] if isinstance(a, str) and (labs == a).any() else -1 for a in actual])
    return np.where(act >= 0, np.argmax(o == np.maximum(act, 0)[:, None], 1), 999), np.cumsum(np.take_along_axis(Pt, o, 1), 1)
rows = []
for name, C in CS.items():
    o = np.argsort(-C, 1); cum = np.cumsum(np.take_along_axis(C, o, 1), 1); r3 = np.argmax(o == ci[:, None], 1)
    def tri(q, km, m, nm):
        K = (cum < q).sum(1) + 1; bet = m & (K <= km); h = bet & (r3 < K)
        return dict(n_day=bet.sum() / nd[nm], hit=h.sum() / max(bet.sum(), 1), roi=pay[h].sum() / max(100 * K[bet].sum(), 1))
    grid = [((q, km), tri(q, km, isS, "S")) for q in np.round(np.arange(0.6, 0.951, 0.01), 2) for km in (13, 16, 20, 25, 30)]
    c13 = cum[:, 12]; th = np.sort(c13[isS])[::-1][int(18 * nd["S"]) - 1]
    for lab_ in ("3連単 fixed 13", "3連単 variable, hit>=.88"):
        if lab_.endswith("13"):
            bS = isS & (c13 >= th); bT = isT & (c13 >= th)
            sS = dict(n_day=bS.sum() / nd["S"], hit=(r3[bS] < 13).mean(), roi=pay[bT & False].sum()); sT = dict(n_day=bT.sum() / nd["T"], hit=(r3[bT] < 13).mean(), roi=pay[bT & (r3 < 13)].sum() / (1300 * bT.sum()))
        else:
            cand = [x for x in grid if abs(x[1]["n_day"] - 18) <= 1.8 and x[1]["hit"] >= 0.88]
            (q, km), sS = max(cand, key=lambda x: x[1]["roi"]); sT = tri(q, km, isT, "T")
        rows.append(dict(model=name, bet=lab_, test_day=round(sT["n_day"], 1), test_hit=round(sT["hit"], 4), test_roi=round(sT["roi"], 4)))
    Wp, wl = grp(C, [str(p[0] + 1) for p in P]); Qp, ql = grp(C, ["-".join(str(x + 1) for x in sorted(p[:2])) for p in P])
    rw, cw = rk(Wp, wl, d.tan.values); rq, cq = rk(Qp, ql, d.qui.values); K2 = (cq < 0.6).sum(1) + 1
    ret = np.where(rw == 0, tp, 0) + np.where(rq < K2, qp, 0); hit = (rw == 0) | (rq < K2); inv = 100 * (1 + K2)
    best = None
    for pw in np.round(np.arange(0.55, 0.85, 0.01), 2):
        b = isS & (cw[:, 0] >= pw) & (K2 <= 2)
        if abs(b.sum() / nd["S"] - 18) <= 1.8 and hit[b].mean() >= 0.88:
            r = ret[b].sum() / inv[b].sum()
            if best is None or r > best[1]: best = (pw, r)
    if best:
        b = isT & (cw[:, 0] >= best[0]) & (K2 <= 2)
        rows.append(dict(model=name, bet=f"win + quinella (win p >= {best[0]})", test_day=round(b.sum() / nd["T"], 1), test_hit=round(hit[b].mean(), 4), test_roi=round(ret[b].sum() / inv[b].sum(), 4)))
pd.set_option("display.width", 200); print(pd.DataFrame(rows).to_string(index=False))
