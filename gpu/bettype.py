"""Other bet types from the same 120 trifecta probabilities (equal stakes, 100 yen a ticket, official payouts, no odds used).
  3連単 trifecta (ordered 1-2-3), 3連複 trio (set of 3), 2連単 exacta (ordered 1-2), 2連複 quinella (pair), 単勝 win
Rule per type (q, kmax): buy the smallest set of tickets reaching total probability q; skip the race if more than kmax.
Chosen on 2025-07..12 at ~18 races/day (max return subject to hit >= limit), scored once on 2026-01..11-30.
Usage: python gpu/bettype.py [model]  model: HIST+gbm (default) | PROD"""
import glob, itertools, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

res = os.path.join(H.W, "mixres"); lp = os.path.join(H.W, "lab_preds")
kg, Cg = H.load_npz_list(sorted(glob.glob(f"{res}/preds_gbm_rate_p*.npz")))
def wavg(items):
    L = sum(n * np.log(np.clip(H.load_npz_list([f"{lp}/preds_{t}.npz"])[1], 1e-12, 1)) for t, n in items) / sum(n for _, n in items)
    C = np.exp(L - L.max(1, keepdims=True)); return C / C.sum(1, keepdims=True)
name = sys.argv[1] if len(sys.argv) > 1 else "HIST+gbm"
if name == "PROD":
    kn, Cn = H.load_npz_list(sorted(glob.glob(f"{res}/preds_nn_emb_p*.npz"))); C = H.blend(Cn, Cg)
else:
    C = H.blend(wavg([("hist_h15", 3), ("hist_h15_s4_30", 27)]), Cg, 0.6)

races = H.race_table()
kr = pd.read_parquet(f"{H.W}/k_races.parquet", columns=["date", "jcd", "rno", "trio", "trio_pay", "exa", "exa_pay", "qui", "qui_pay", "tan", "tan_pay"])
kr["date"] = pd.to_datetime(kr.date)
d = kg.merge(races, on=["date", "jcd", "rno"], how="left").merge(kr, on=["date", "jcd", "rno"], how="left")
ok = d.eligible.fillna(False).values & (d.ci.fillna(-1).values >= 0)
isv = ((d.date >= H.VALID[0]) & (d.date <= H.VALID[1])).values; ist = ((d.date >= H.TEST[0]) & (d.date <= H.TEST[1])).values
nd = {"v": d.date[isv].nunique(), "t": d.date[ist].nunique()}
P = H.PERMS

def group(keyfn, labels):
    """Sum the 120 order probabilities into bet-type tickets; returns (n, n_tickets) probabilities and ticket labels."""
    lab = sorted(set(labels)); idx = {l: n for n, l in enumerate(lab)}
    M = np.zeros((120, len(lab)))
    for n, l in enumerate(labels): M[n, idx[l]] = 1
    return C @ M, np.array(lab)
types = {
    "3連単 trifecta": (C, H.PERM_STR, d.tri.values if "tri" in d else None, d.tri_pay.values),
}
lt = ["-".join(str(x + 1) for x in sorted(p)) for p in P]; T, tl = group(None, lt); types["3連複 trio"] = (T, tl, d.trio.values, d.trio_pay.values)
le = [f"{p[0]+1}-{p[1]+1}" for p in P]; E, el = group(None, le); types["2連単 exacta"] = (E, el, d.exa.values, d.exa_pay.values)
lq = ["-".join(str(x + 1) for x in sorted(p[:2])) for p in P]; Q, ql = group(None, lq); types["2連複 quinella"] = (Q, ql, d.qui.values, d.qui_pay.values)
lw = [str(p[0] + 1) for p in P]; Wn, wl = group(None, lw); types["単勝 win"] = (Wn, wl, d.tan.values, d.tan_pay.values)
kr_tri = pd.read_parquet(f"{H.W}/k_races.parquet", columns=["date", "jcd", "rno", "tri"]); kr_tri["date"] = pd.to_datetime(kr_tri.date)
types["3連単 trifecta"] = (C, H.PERM_STR, kg.merge(kr_tri, on=["date", "jcd", "rno"], how="left").tri.values, d.tri_pay.values)

rows = []
for tname, (Pt, labs, actual, pay) in types.items():
    n_t = Pt.shape[1]
    o = np.argsort(-Pt, 1); Ps = np.take_along_axis(Pt, o, 1); cum = np.cumsum(Ps, 1)
    act = np.array([np.where(labs == a)[0][0] if isinstance(a, str) and (labs == a).any() else -1 for a in actual])
    rank = np.where(act >= 0, np.argmax(o == np.maximum(act, 0)[:, None], 1), 999)
    pay = np.nan_to_num(pay.astype(float))
    def ev(q, km, m, nm):
        K = (cum < q).sum(1) + 1; bet = m & ok & (K <= km) & (act >= 0); h = bet & (rank < K)
        return dict(n_day=bet.sum() / nd[nm], hit=h.sum() / max(bet.sum(), 1), roi=pay[h].sum() / max(100 * K[bet].sum(), 1), tickets=K[bet].mean() if bet.any() else 0)
    grid = [((q, km), ev(q, km, isv, "v")) for q in np.round(np.arange(0.50, 0.991, 0.01), 2) for km in range(1, min(n_t, 30) + 1)]
    for lim in (0.90, 0.88, 0.85, 0.80, 0.0):
        cand = [x for x in grid if abs(x[1]["n_day"] - 18) <= 1.8 and x[1]["hit"] >= lim]
        if not cand: continue
        (q, km), r = max(cand, key=lambda x: x[1]["roi"]); t = ev(q, km, ist, "t")
        rows.append(dict(bet_type=tname, hit_at_least=lim, q=q, kmax=km, valid_hit=round(r["hit"], 4), valid_roi=round(r["roi"], 4),
                         test_day=round(t["n_day"], 1), test_tickets=round(t["tickets"], 1), test_hit=round(t["hit"], 4), test_roi=round(t["roi"], 4)))
pd.set_option("display.width", 220)
out = pd.DataFrame(rows); print(f"model: {name}"); print(out.to_string(index=False)); out.to_csv(os.path.join(H.W, f"lab_bettype_{name.replace('+','_')}.csv"), index=False)
