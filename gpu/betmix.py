"""Mixing bet types in one race (equal 100-yen tickets, official payouts, no odds): per race buy the top-k1 win tickets
plus the smallest quinella / trio / exacta set reaching q2 (at most k2 tickets). A race counts as a hit if any ticket pays.
Races are bet only if the win part's probability >= pw (sets the volume). Chosen on 2025-07..12, scored once on 2026."""
import glob, os, sys, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
res = os.path.join(H.W, "mixres"); lp = os.path.join(H.W, "lab_preds")
kg, Cg = H.load_npz_list(sorted(glob.glob(f"{res}/preds_gbm_rate_p*.npz")))
L = sum(n * np.log(np.clip(H.load_npz_list([f"{lp}/preds_{t}.npz"])[1], 1e-12, 1)) for t, n in (("hist_h15", 3), ("hist_h15_s4_30", 27))) / 30
Ch = np.exp(L - L.max(1, keepdims=True)); Ch /= Ch.sum(1, keepdims=True); C = H.blend(Ch, Cg, 0.6)
races = H.race_table()
kr = pd.read_parquet(f"{H.W}/k_races.parquet", columns=["date", "jcd", "rno", "trio", "trio_pay", "exa", "exa_pay", "qui", "qui_pay", "tan", "tan_pay"]); kr["date"] = pd.to_datetime(kr.date)
d = kg.merge(races, on=["date", "jcd", "rno"], how="left").merge(kr, on=["date", "jcd", "rno"], how="left")
ok = d.eligible.fillna(False).values & (d.ci.fillna(-1).values >= 0)
isv = ((d.date >= H.VALID[0]) & (d.date <= H.VALID[1])).values; ist = ((d.date >= H.TEST[0]) & (d.date <= H.TEST[1])).values
nd = {"v": d.date[isv].nunique(), "t": d.date[ist].nunique()}
P = H.PERMS
def grp(labels):
    lab = sorted(set(labels)); ix = {l: n for n, l in enumerate(lab)}; M = np.zeros((120, len(lab)))
    for n, l in enumerate(labels): M[n, ix[l]] = 1
    return C @ M, np.array(lab)
Wp, wl = grp([str(p[0] + 1) for p in P])
sec = {"quinella": (*grp(["-".join(str(x + 1) for x in sorted(p[:2])) for p in P]), d.qui.values, d.qui_pay.values),
       "trio": (*grp(["-".join(str(x + 1) for x in sorted(p)) for p in P]), d.trio.values, d.trio_pay.values),
       "exacta": (*grp([f"{p[0]+1}-{p[1]+1}" for p in P]), d.exa.values, d.exa_pay.values)}
def ranks(Pt, labs, actual):
    o = np.argsort(-Pt, 1); act = np.array([np.where(labs == a)[0][0] if isinstance(a, str) and (labs == a).any() else -1 for a in actual])
    return o, np.where(act >= 0, np.argmax(o == np.maximum(act, 0)[:, None], 1), 999), np.cumsum(np.take_along_axis(Pt, o, 1), 1)
ow, rw, cw = ranks(Wp, wl, d.tan.values); tpay = np.nan_to_num(d.tan_pay.values.astype(float))
rows = []
for sname, (Ps_, labs, act, spay) in sec.items():
    os_, rs, cs = ranks(Ps_, labs, act); spay = np.nan_to_num(spay.astype(float))
    def ev(k1, pw, q2, k2, m, nm):
        K2 = np.where(q2 > 0, (cs < q2).sum(1) + 1, 0)
        bet = m & ok & (cw[:, k1 - 1] >= pw) & (K2 <= k2) & (rw < 999)
        hw = bet & (rw < k1); hs = bet & (rs < K2)
        inv = 100 * (k1 + K2[bet]).sum(); ret = tpay[hw].sum() + spay[hs].sum()
        return dict(n_day=bet.sum() / nd[nm], hit=(hw | hs)[bet].mean() if bet.any() else 0, roi=ret / max(inv, 1), t=(k1 + K2[bet]).mean() if bet.any() else 0)
    grid = []
    for k1 in (1, 2):
        for pw in np.round(np.arange(0.30, 0.96, 0.01), 2):
            for q2 in (0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9):
                for k2 in (1, 2, 3, 4, 6, 8):
                    if q2 == 0 and k2 > 1: continue
                    r = ev(k1, pw, q2, k2, isv, "v")
                    if abs(r["n_day"] - 18) <= 1.8: grid.append(((k1, pw, q2, k2), r))
    for lim in (0.88, 0.85, 0.0):
        cand = [x for x in grid if x[1]["hit"] >= lim]
        if not cand: continue
        g, r = max(cand, key=lambda x: x[1]["roi"]); t = ev(*g, ist, "t")
        rows.append(dict(mix=f"win x{g[0]} + {sname}", hit_at_least=lim, win_p_min=g[1], q2=g[2], k2=g[3], valid_hit=round(r["hit"], 4), valid_roi=round(r["roi"], 4),
                         test_day=round(t["n_day"], 1), test_tickets=round(t["t"], 1), test_hit=round(t["hit"], 4), test_roi=round(t["roi"], 4)))
pd.set_option("display.width", 220); print(pd.DataFrame(rows).to_string(index=False))
