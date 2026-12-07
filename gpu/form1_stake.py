"""Form 1 (3連単, variable tickets, HIST+gbm): (q, kmax) = (0.78, 16) from varticket.py (chosen on 2025H2 for 18/day, hit>=.80).
Compares equal stakes with stakes in proportion to model probability (budget 300 yen x tickets, 100-yen units, min 100) on valid,
then scores 2026 once."""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
races = H.race_table(); res = os.path.join(H.W, "mixres"); lp = os.path.join(H.W, "lab_preds")
kg, Cg = H.load_npz_list(sorted(glob.glob(f"{res}/preds_gbm_rate_p*.npz")))
L = sum(n * np.log(np.clip(H.load_npz_list([f"{lp}/preds_{t}.npz"])[1], 1e-12, 1)) for t, n in (("hist_h15", 3), ("hist_h15_s4_30", 27))) / 30
Ch = np.exp(L - L.max(1, keepdims=True)); Ch /= Ch.sum(1, keepdims=True); C = H.blend(Ch, Cg, 0.6)
d = kg.merge(races, on=["date", "jcd", "rno"], how="left")
ok = d.eligible.fillna(False).values & (d.ci.fillna(-1).values >= 0); ci = d.ci.fillna(0).values.astype(int); pay = np.nan_to_num(d.tri_pay.values.astype(float))
isv = ok & ((d.date >= H.VALID[0]) & (d.date <= H.VALID[1])).values; ist = ok & ((d.date >= H.TEST[0]) & (d.date <= H.TEST[1])).values
o = np.argsort(-C, 1); Ps = np.take_along_axis(C, o, 1); cum = np.cumsum(Ps, 1); win = o == ci[:, None]; col = np.arange(120)[None]
for q, km in ((0.78, 16), (0.88, 26)):
    K = (cum < q).sum(1) + 1; buy = (col < K[:, None]) & (K[:, None] <= km)
    for stake in ("eq", "prob"):
        if stake == "eq": Wt = buy * 100.0
        else: Wt = np.where(buy, np.maximum(100, np.round(300.0 * K[:, None] * Ps / np.maximum((Ps * buy).sum(1, keepdims=True), 1e-12) / 100) * 100), 0)
        hw = (Wt * win).sum(1); bet = K <= km
        r = {}
        for nm, m in (("valid", isv), ("test", ist)):
            b = m & bet; r[nm] = f"{b.sum() / d.date[m].nunique():5.1f}/day tickets {K[b].mean():4.1f} yen {Wt[b].sum(1).mean():5.0f}  hit {(hw[b] > 0).mean():.4f}  return {(hw[b] / 100 * pay[b]).sum() / Wt[b].sum():.4f}"
        print(f"q {q} kmax {km} {stake:4s} | valid {r['valid']} | test {r['test']}")
