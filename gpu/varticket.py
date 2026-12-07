"""Variable ticket count per race. Rule (q, kmax): buy the smallest set of orders whose total probability reaches q;
bet the race only if that set has at most kmax tickets. 100 yen per ticket (equal stakes, official trifecta payout).
(q, kmax) is chosen on the validation period (2025-07..12) for each target volume; the test period (2026-01..11) is scored once.
Usage: python gpu/varticket.py   (scores production and the history blend)"""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

races = H.race_table(); res = os.path.join(H.W, "mixres"); lp = os.path.join(H.W, "lab_preds")
kg, Cg = H.load_npz_list(sorted(glob.glob(f"{res}/preds_gbm_rate_p*.npz")))
kn, Cn = H.load_npz_list(sorted(glob.glob(f"{res}/preds_nn_emb_p*.npz")))
def wavg(items):
    L = sum(n * np.log(np.clip(H.load_npz_list([f"{lp}/preds_{t}.npz"])[1], 1e-12, 1)) for t, n in items) / sum(n for _, n in items)
    C = np.exp(L - L.max(1, keepdims=True)); return C / C.sum(1, keepdims=True)
MODELS = {"PROD": H.blend(Cn, Cg), "HIST+gbm": H.blend(wavg([("hist_h15", 3), ("hist_h15_s4_30", 27)]), Cg, 0.6)}
extra = [a for a in sys.argv[1:]]
for t in extra: MODELS[t] = H.load_npz_list(sorted(glob.glob(f"{lp}/preds_{t}.npz")))[1]

d = kg.merge(races, on=["date", "jcd", "rno"], how="left")
ci = d.ci.fillna(-1).astype(int).values; ok = d.eligible.fillna(False).values & (ci >= 0)
pay = d.tri_pay.fillna(0).values
isv = ((d.date >= H.VALID[0]) & (d.date <= H.VALID[1])).values; ist = ((d.date >= H.TEST[0]) & (d.date <= H.TEST[1])).values
ndays = {"valid": d.date[isv].nunique(), "test": d.date[ist].nunique()}
QS = np.round(np.arange(0.60, 0.951, 0.01), 2); KM = np.arange(3, 31)

def stats(K, r, m, nm):
    bet = m & ok & (K > 0); h = bet & (r < K)
    n = bet.sum(); t = K[bet].sum()
    return dict(n_day=n / ndays[nm], hit=h.sum() / max(n, 1), roi=(pay[h].sum()) / max(100 * t, 1), tickets=t / max(n, 1))

out = {}
for name, C in MODELS.items():
    o = np.argsort(-C, 1); P = np.take_along_axis(C, o, 1); cum = np.cumsum(P, 1)
    r = np.argmax(o == np.maximum(ci, 0)[:, None], 1)                      # rank of the actual order (0 = most likely)
    grid = []
    for q in QS:
        Kq = (cum < q).sum(1) + 1                                             # smallest set reaching q
        for km in KM:
            K = np.where(Kq <= km, Kq, 0)
            v = stats(K, r, isv, "valid"); grid.append((q, km, v))
    fixed = {}
    for vol in (5, 10, 18, 25):                                               # fixed 13 tickets at the same volume, for reference
        th = np.sort(cum[isv & ok, 12])[::-1][int(vol * ndays["valid"]) - 1]
        K = np.where(cum[:, 12] >= th, 13, 0); fixed[vol] = (stats(K, r, isv, "valid"), stats(K, r, ist, "test"))
    rows = []
    for vol in (5, 10, 18, 25):
        cand = [g for g in grid if abs(g[2]["n_day"] - vol) <= 0.1 * vol]
        for goal in ("hit", "roi", "roi|hit>=.88", "roi|hit>=.85", "roi|hit>=.80"):
            cc = cand if "|" not in goal else [g for g in cand if g[2]["hit"] >= float(goal.split(">=")[1])]
            if not cc: continue
            q, km, v = max(cc, key=lambda g: g[2][goal.split("|")[0]])
            Kq = (cum < q).sum(1) + 1; K = np.where(Kq <= km, Kq, 0); t = stats(K, r, ist, "test")
            rows.append(dict(model=name, target_per_day=vol, chosen_for=goal, q=q, kmax=int(km), valid_hit=round(v["hit"], 4), valid_roi=round(v["roi"], 4),
                             test_per_day=round(t["n_day"], 1), test_tickets=round(t["tickets"], 1), test_hit=round(t["hit"], 4), test_roi=round(t["roi"], 4)))
        fv, ft = fixed[vol]
        rows.append(dict(model=name, target_per_day=vol, chosen_for="fixed 13", q=None, kmax=13, valid_hit=round(fv["hit"], 4), valid_roi=round(fv["roi"], 4),
                         test_per_day=round(ft["n_day"], 1), test_tickets=13.0, test_hit=round(ft["hit"], 4), test_roi=round(ft["roi"], 4)))
    out[name] = rows
pd.set_option("display.width", 250)
allr = pd.DataFrame([r for v in out.values() for r in v])
print(allr.to_string(index=False))
allr.to_csv(os.path.join(H.W, "lab_varticket.csv"), index=False)
