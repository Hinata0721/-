"""Robustness of the fixed rule 'win top-1 + quinella set reaching 0.6 (<=2 tickets), races with win prob >= PW'.
Rule fixed from validation; reports 2026 month by month, a bootstrap interval by day, other models, and nearby settings."""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
res = os.path.join(H.W, "mixres"); lp = os.path.join(H.W, "lab_preds")
kg, Cg = H.load_npz_list(sorted(glob.glob(f"{res}/preds_gbm_rate_p*.npz")))
kn, Cn = H.load_npz_list(sorted(glob.glob(f"{res}/preds_nn_emb_p*.npz")))
L = sum(n * np.log(np.clip(H.load_npz_list([f"{lp}/preds_{t}.npz"])[1], 1e-12, 1)) for t, n in (("hist_h15", 3), ("hist_h15_s4_30", 27))) / 30
Ch = np.exp(L - L.max(1, keepdims=True)); Ch /= Ch.sum(1, keepdims=True)
races = H.race_table()
kr = pd.read_parquet(f"{H.W}/k_races.parquet", columns=["date", "jcd", "rno", "qui", "qui_pay", "tan", "tan_pay"]); kr["date"] = pd.to_datetime(kr.date)
d = kg.merge(races, on=["date", "jcd", "rno"], how="left").merge(kr, on=["date", "jcd", "rno"], how="left")
ok = d.eligible.fillna(False).values & (d.ci.fillna(-1).values >= 0)
isv = ((d.date >= H.VALID[0]) & (d.date <= H.VALID[1])).values; ist = ((d.date >= H.TEST[0]) & (d.date <= H.TEST[1])).values
P = H.PERMS
def grp(C, labels):
    lab = sorted(set(labels)); ix = {l: n for n, l in enumerate(lab)}; M = np.zeros((120, len(lab)))
    for n, l in enumerate(labels): M[n, ix[l]] = 1
    return C @ M, np.array(lab)
def run(C, pw, q2=0.6, k2=2):
    Wp, wl = grp(C, [str(p[0] + 1) for p in P]); Qp, ql = grp(C, ["-".join(str(x + 1) for x in sorted(p[:2])) for p in P])
    def rk(Pt, labs, actual):
        o = np.argsort(-Pt, 1); act = np.array([np.where(labs == a)[0][0] if isinstance(a, str) and (labs == a).any() else -1 for a in actual])
        return np.where(act >= 0, np.argmax(o == np.maximum(act, 0)[:, None], 1), 999), np.cumsum(np.take_along_axis(Pt, o, 1), 1)
    rw, cw = rk(Wp, wl, d.tan.values); rq, cq = rk(Qp, ql, d.qui.values)
    K2 = (cq < q2).sum(1) + 1; bet = ok & (cw[:, 0] >= pw) & (K2 <= k2) & (rw < 999)
    inv = 100 * (1 + K2); ret = np.where(rw == 0, np.nan_to_num(d.tan_pay.values.astype(float)), 0) + np.where(rq < K2, np.nan_to_num(d.qui_pay.values.astype(float)), 0)
    hit = (rw == 0) | (rq < K2)
    return pd.DataFrame({"date": d.date, "bet": bet, "inv": inv, "ret": ret, "hit": hit})
def summ(t, m):
    t = t[m & t.bet.values]; return dict(n_day=round(len(t) / d.date[m].nunique(), 1), hit=round(t.hit.mean(), 4), roi=round(t.ret.sum() / t.inv.sum(), 4))
rows = []
Cgh = H.load_npz_list([f"{lp}/preds_gbm_hist.npz"])[1]
for name, C in (("HIST+gbm", H.blend(Ch, Cg, 0.6)), ("HIST+gbm_hist", H.blend(Ch, Cgh, 0.6))):
    for pw in (0.66, 0.68, 0.70):
        t = run(C, pw); rows.append(dict(model=name, win_p_min=pw, **{f"valid_{k}": v for k, v in summ(t, isv).items()}, **{f"test_{k}": v for k, v in summ(t, ist).items()}))
pd.set_option("display.width", 220); print(pd.DataFrame(rows).to_string(index=False))
t = run(H.blend(Ch, Cg, 0.6), 0.70); tt = t[ist & t.bet.values].copy(); tt["m"] = tt.date.dt.strftime("%Y-%m")
print(tt.groupby("m").apply(lambda g: pd.Series(dict(races=len(g), hit=round(g.hit.mean(), 3), roi=round(g.ret.sum() / g.inv.sum(), 3)))).T.to_string())
days = tt.groupby("date").agg(inv=("inv", "sum"), ret=("ret", "sum"), h=("hit", "sum"), n=("hit", "size")); rng = np.random.default_rng(0); bs = []
for _ in range(2000):
    s = days.iloc[rng.integers(0, len(days), len(days))]; bs.append((s.h.sum() / s.n.sum(), s.ret.sum() / s.inv.sum()))
bs = np.array(bs); print(f"2026 bootstrap by day, 95% interval: hit {np.percentile(bs[:,0],2.5):.3f}-{np.percentile(bs[:,0],97.5):.3f}, return {np.percentile(bs[:,1],2.5):.3f}-{np.percentile(bs[:,1],97.5):.3f}")
