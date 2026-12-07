"""Stacking of every model with 2025-07..12 / 2026 predictions, plus calibration.
Blend = softmax( sum_m w_m * log C_m ) ** with per-model weights w_m >= 0 fitted to maximise the validation log-likelihood
(the weights' total acts as a sharpness/temperature, so calibration is fitted at the same time). Also a pure temperature fit
on the production mix. Test (2026) is scored once with the weights fixed from validation.
Writes work/lab_preds/preds_stack.npz for the other scripts (variable tickets, bet types)."""
import glob, os, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

res = os.path.join(H.W, "mixres"); lp = os.path.join(H.W, "lab_preds")
kg, Cg = H.load_npz_list(sorted(glob.glob(f"{res}/preds_gbm_rate_p*.npz")))
def L_of(paths_or_items):
    if isinstance(paths_or_items[0], tuple):
        return sum(n * np.log(np.clip(H.load_npz_list([f"{lp}/preds_{t}.npz"])[1], 1e-12, 1)) for t, n in paths_or_items) / sum(n for _, n in paths_or_items)
    return np.log(np.clip(H.load_npz_list(paths_or_items)[1], 1e-12, 1))
M = {"prod_gbm9": np.log(np.clip(Cg, 1e-12, 1)),
     "prod_nn30": L_of(sorted(glob.glob(f"{res}/preds_nn_emb_p*.npz"))),
     "hist30": L_of([("hist_h15", 3), ("hist_h15_s4_30", 27)]),
     "hist_other9": L_of([("hist_h30", 3), ("hist_h30_big", 3), ("hist_h30_slow", 3)]),
     "gpu_plain15": L_of([("repro_d64", 3), ("d128_l4", 3), ("d128_l6", 3), ("d64_mr10", 3), ("d128_l4_wd", 3)]),
     "cov_l03": L_of([("cov_l03", 3)])}
for t in ("gbm_hist", "cov_l1", "cov_l3"):                       # added when those runs exist
    if os.path.exists(f"{lp}/preds_{t}.npz"): M[t] = L_of([(t, 3)])
names = list(M); A = np.stack([M[n] for n in names])            # (m, races, 120)
races = H.race_table(); d = kg.merge(races, on=["date", "jcd", "rno"], how="left")
ci = d.ci.fillna(-1).astype(int).values
isv = ((d.date >= H.VALID[0]) & (d.date <= H.VALID[1])).values & (ci >= 0)
ist = ((d.date >= H.TEST[0]) & (d.date <= H.TEST[1])).values & (ci >= 0)
Av = A[:, isv, :]; yv = ci[isv]

def nll(w, Ax, y):
    S = np.tensordot(w, Ax, 1); S -= S.max(1, keepdims=True)
    lse = np.log(np.exp(S).sum(1)); return -(S[np.arange(len(y)), y] - lse).mean()
def fit(idx):
    w0 = np.full(len(idx), 1.0 / len(idx))
    r = minimize(lambda w: nll(w, Av[idx], yv), w0, method="L-BFGS-B", bounds=[(0, 3)] * len(idx))
    return r.x
def C_of(w, idx):
    S = np.tensordot(w, A[idx], 1); S -= S.max(1, keepdims=True); C = np.exp(S); return C / C.sum(1, keepdims=True)

rows, keep = [], {}
pn = [names.index("prod_nn30"), names.index("prod_gbm9")]
for label, idx, w in (("PROD 50/50 (as is)", pn, np.array([0.5, 0.5])),
                      ("PROD + temperature fit", pn, None),
                      ("hist30 + gbm9 (fitted)", [names.index("hist30"), names.index("prod_gbm9")], None),
                      ("ALL models stacked (fitted)", list(range(len(names))), None)):
    if w is None:
        w = fit(idx) if label != "PROD + temperature fit" else 0.5 * np.ones(2) * minimize(lambda t: nll(0.5 * t[0] * np.ones(2), Av[idx], yv), [1.0], bounds=[(0.3, 3)]).x[0]
    C = C_of(w, idx); r = H.score(kg, C, races, per_day=18.0)
    keep[label] = C
    rows.append(dict(model=label, weights=dict(zip([names[i] for i in idx], np.round(w, 3))), valid_ll=r["valid"]["ll"], test_ll=r["test"]["ll"],
                     test_day=r["test"]["per_day"], test_hit=r["test"]["hit"], test_roi=r["test"]["roi_equal"]))
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 200)
print(pd.DataFrame(rows).to_string(index=False))
C = keep["ALL models stacked (fitted)"]
np.savez_compressed(f"{lp}/preds_stack.npz", C=C.astype(np.float32), date=kg.date.dt.strftime("%Y%m%d").astype(int).values, jcd=kg.jcd.values, rno=kg.rno.values)
# calibration check on the test period: predicted coverage of the 13 tickets vs actual hit rate, in bins
o = np.argsort(-C, 1)[:, :13]; conf = np.take_along_axis(C, o, 1).sum(1); hit = (o == ci[:, None]).any(1)
b = pd.cut(conf[ist], [0, .4, .5, .6, .7, .75, .8, .85, .9, 1])
print(pd.DataFrame({"predicted": conf[ist], "actual": hit[ist]}).groupby(b, observed=True).agg(n=("actual", "size"), predicted=("predicted", "mean"), actual=("actual", "mean")).round(3))
