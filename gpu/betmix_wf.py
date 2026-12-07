"""Independent check of 'win top-1 + quinella set reaching 0.6 (<=2 tickets), races with win prob >= PW' on the
walk-forward years 2023-01..2025-06 (history network only; each half-year predicted by a model trained only on earlier races).
The rule was chosen on 2025-07..12 before these numbers were looked at."""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
lp = os.path.join(H.W, "lab_preds")
ks, Ls = [], []
for p in sorted(glob.glob(f"{lp}/preds_wf_*.npz")):
    z = np.load(p); ks.append(pd.DataFrame({"date": pd.to_datetime(z["date"].astype(str)), "jcd": z["jcd"].astype(int), "rno": z["rno"].astype(int)})); Ls.append(z["C"].astype(np.float64))
k = pd.concat(ks, ignore_index=True); C = np.concatenate(Ls); C /= C.sum(1, keepdims=True)
kr = pd.read_parquet(f"{H.W}/k_races.parquet", columns=["date", "jcd", "rno", "tri", "qui", "qui_pay", "tan", "tan_pay"]); kr["date"] = pd.to_datetime(kr.date)
f = pd.read_parquet(f"{H.W}/features.parquet", columns=["date", "jcd", "rno", "lane", "motor_2", "rc_n", "wind", "ex_time"])
f = f[(f.date >= "2023-01-01") & (f.date <= "2025-06-30")]; g = f.groupby(["date", "jcd", "rno"])
el = pd.DataFrame({"n": g.size(), "ex": g.ex_time.count(), "m0": g.motor_2.min().fillna(0) <= 0, "rc0": g.rc_n.min().fillna(0) <= 0, "wind": g.wind.max()}).reset_index()
el["eligible"] = (el.n == 6) & (el.ex == 6) & ~el.m0 & ~el.rc0 & (el.wind.fillna(0) <= 4)
d = k.merge(el[["date", "jcd", "rno", "eligible"]], on=["date", "jcd", "rno"], how="left").merge(kr, on=["date", "jcd", "rno"], how="left")
ok = d.eligible.fillna(False).values & d.tri.notna().values
P = H.PERMS
def grp(labels):
    lab = sorted(set(labels)); ix = {l: n for n, l in enumerate(lab)}; M = np.zeros((120, len(lab)))
    for n, l in enumerate(labels): M[n, ix[l]] = 1
    return C @ M, np.array(lab)
def rk(Pt, labs, actual):
    o = np.argsort(-Pt, 1); act = np.array([np.where(labs == a)[0][0] if isinstance(a, str) and (labs == a).any() else -1 for a in actual])
    return np.where(act >= 0, np.argmax(o == np.maximum(act, 0)[:, None], 1), 999), np.cumsum(np.take_along_axis(Pt, o, 1), 1)
Wp, wl = grp([str(p[0] + 1) for p in P]); Qp, ql = grp(["-".join(str(x + 1) for x in sorted(p[:2])) for p in P])
rw, cw = rk(Wp, wl, d.tan.values); rq, cq = rk(Qp, ql, d.qui.values)
K2 = (cq < 0.6).sum(1) + 1
ret = np.where(rw == 0, np.nan_to_num(d.tan_pay.values.astype(float)), 0) + np.where(rq < K2, np.nan_to_num(d.qui_pay.values.astype(float)), 0)
hit = (rw == 0) | (rq < K2); inv = 100 * (1 + K2)
d["half"] = d.date.dt.year.astype(str) + np.where(d.date.dt.month <= 6, "H1", "H2")
rows = []
for pw in (0.68, 0.70):
    bet = ok & (cw[:, 0] >= pw) & (K2 <= 2) & (rw < 999)
    for h, m in [("ALL 2023-01..2025-06", np.ones(len(d), bool))] + [(h, (d.half == h).values) for h in sorted(d.half.unique())]:
        b = bet & m
        rows.append(dict(win_p_min=pw, period=h, races_day=round(b.sum() / d.date[m].nunique(), 1), hit=round(hit[b].mean(), 4), roi=round(ret[b].sum() / inv[b].sum(), 4)))
print(pd.DataFrame(rows).to_string(index=False))
