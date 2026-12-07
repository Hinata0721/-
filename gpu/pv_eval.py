"""Before / after the 直前情報 inputs, same procedure for every model:
rules chosen on 2025-07..12 (valid), 2026-01-01..11-30 scored once. ~18 races/day.
  fixed 13: production's form (13 tickets, line set on valid for 18/day), equal stakes
  form 1  : 3連単 variable tickets (q, kmax) - chosen for 18/day, hit >= .80, best return (equal stakes); also prob stakes
  form 2  : 単勝 top-1 + 2連複 set reaching .6 (<=2) for races with win p >= pw - pw chosen for 18/day, hit >= .88, best return; also prob x3
Skip rule in two versions: wind from the K file (as in earlier tests) and wind from the 直前情報 (what production sees live)."""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
res = os.path.join(H.W, "mixres"); lp = os.path.join(H.W, "lab_preds")
kg, Cg = H.load_npz_list(sorted(glob.glob(f"{res}/preds_gbm_rate_p*.npz")))
kn, Cn = H.load_npz_list(sorted(glob.glob(f"{res}/preds_nn_emb_p*.npz")))
def one(t): return H.load_npz_list([f"{lp}/preds_{t}.npz"])
L = sum(n * np.log(np.clip(one(t)[1], 1e-12, 1)) for t, n in (("hist_h15", 3), ("hist_h15_s4_30", 27))) / 30
Ch = np.exp(L - L.max(1, keepdims=True)); Ch /= Ch.sum(1, keepdims=True)
kp, Cpn = one("pv_hist"); kq, Cpg = one("gbm_pv")
for k in (kn, one("hist_h15")[0], kp, kq): assert (k.values == kg.values).all()
MODELS = {"PROD (production mix)": H.blend(Cn, Cg), "BEFORE: history net + LightGBM": H.blend(Ch, Cg, 0.6),
          "AFTER: + 直前情報 (net and LightGBM)": H.blend(Cpn, Cpg, 0.6),
          "  part: 直前情報 net only": H.blend(Cpn, Cg, 0.6), "  part: 直前情報 LightGBM only": H.blend(Ch, Cpg, 0.6)}

kr = pd.read_parquet(f"{H.W}/k_races.parquet", columns=["date", "jcd", "rno", "tri", "tri_pay", "qui", "qui_pay", "tan", "tan_pay"]); kr["date"] = pd.to_datetime(kr.date)
kr["ci"] = kr.tri.map({s: n for n, s in enumerate(H.PERM_STR)}).fillna(-1).astype(int)
f = pd.read_parquet(f"{H.W}/features.parquet", columns=["date", "jcd", "rno", "lane", "motor_2", "rc_n", "wind", "ex_time"]); f = f[f.date >= H.VALID[0]]
g = f.groupby(["date", "jcd", "rno"])
el = pd.DataFrame({"n": g.size(), "ex": g.ex_time.count(), "m0": g.motor_2.apply(lambda s: (s.fillna(0) <= 0).any()),
                   "rc0": g.rc_n.apply(lambda s: (s.fillna(0) <= 0).any()), "wind_k": g.wind.max()}).reset_index()
pv = pd.read_parquet(f"{H.W}/lab_previews.parquet", columns=["date", "jcd", "rno", "pv_wind"]).groupby(["date", "jcd", "rno"]).pv_wind.first().rename("wind_pv").reset_index()
el = el.merge(pv, on=["date", "jcd", "rno"], how="left"); el["wind_pv"] = el.wind_pv.fillna(el.wind_k)
base = (el.n == 6) & (el.ex == 6) & ~el.m0 & ~el.rc0
el["ok_k"] = base & (el.wind_k.fillna(0) <= 4); el["ok_pv"] = base & (el.wind_pv.fillna(0) <= 4)
d = kg.merge(el[["date", "jcd", "rno", "ok_k", "ok_pv"]], on=["date", "jcd", "rno"], how="left").merge(kr, on=["date", "jcd", "rno"], how="left")
lab = d.ci.fillna(-1).values >= 0; ci = np.maximum(d.ci.fillna(0).values.astype(int), 0)
isv = ((d.date >= H.VALID[0]) & (d.date <= H.VALID[1])).values; ist = ((d.date >= H.TEST[0]) & (d.date <= H.TEST[1])).values
pay = np.nan_to_num(d.tri_pay.values.astype(float)); tp = np.nan_to_num(d.tan_pay.values.astype(float)); qp = np.nan_to_num(d.qui_pay.values.astype(float))
P = H.PERMS; WIN_OF = P[:, 0]
QL = sorted({"-".join(str(x + 1) for x in sorted(p[:2])) for p in P}); QOF = np.array([QL.index("-".join(str(x + 1) for x in sorted(p[:2]))) for p in P])
qa = np.array([QL.index(q) if isinstance(q, str) and q in QL else -1 for q in d.qui]); ta = np.array([int(t) - 1 if isinstance(t, str) and t.isdigit() else -1 for t in d.tan])

rows = []
for wind_src in ("ok_k", "ok_pv"):
    ok = d[wind_src].fillna(False).values & lab; V = ok & isv; T = ok & ist; nd = {"V": d.date[isv].nunique(), "T": d.date[ist].nunique()}
    for name, C in MODELS.items():
        ll = float(np.log(np.clip(C[T, ci[T]], 1e-12, 1)).mean())
        o = np.argsort(-C, 1); Ps = np.take_along_axis(C, o, 1); cum = np.cumsum(Ps, 1); r3 = np.argmax(o == ci[:, None], 1)
        R = dict(skip_wind="K file" if wind_src == "ok_k" else "直前情報", model=name, test_ll=round(ll, 4))
        # fixed 13
        th = np.sort(cum[V, 12])[::-1][int(18 * nd["V"]) - 1]; b = T & (cum[:, 12] >= th); h = b & (r3 < 13)
        R.update(fix13_day=round(b.sum() / nd["T"], 1), fix13_hit=round(h.sum() / b.sum(), 4), fix13_roi=round(pay[h].sum() / (1300 * b.sum()), 4))
        # form 1
        def f1(q, km, m, stake="eq"):
            K = (cum < q).sum(1) + 1; bet = m & (K <= km); col = np.arange(120)[None]; buy = (col < K[:, None]) & bet[:, None]
            Wt = buy * 100.0 if stake == "eq" else np.where(buy, np.maximum(100, np.round(300.0 * K[:, None] * Ps / np.maximum((Ps * buy).sum(1, keepdims=True), 1e-12) / 100) * 100), 0)
            win = (Wt * (o == ci[:, None])).sum(1)
            return bet.sum(), (win[bet] > 0).mean(), (win[bet] / 100 * pay[bet]).sum() / max(Wt[bet].sum(), 1)
        best = None
        for q in np.round(np.arange(0.6, 0.951, 0.01), 2):
            for km in (8, 10, 13, 16, 20, 25, 30):
                n, hit, roi = f1(q, km, V)
                if abs(n / nd["V"] - 18) <= 1.8 and hit >= 0.80 and (best is None or roi > best[2]): best = (q, km, roi)
        if best:
            n, hit, roi = f1(best[0], best[1], T); _, _, roi_p = f1(best[0], best[1], T, "prob")
            R.update(f1_rule=f"q{best[0]} k{best[1]}", f1_day=round(n / nd["T"], 1), f1_hit=round(hit, 4), f1_roi=round(roi, 4), f1_roi_prob=round(roi_p, 4))
        # form 2
        Wp = np.zeros((len(C), 6)); np.add.at(Wp.T, WIN_OF, C.T); Qp = np.zeros((len(C), len(QL))); np.add.at(Qp.T, QOF, C.T)
        wo = Wp.argmax(1); pw_ = Wp.max(1); qo = np.argsort(-Qp, 1); qs = np.take_along_axis(Qp, qo, 1); K2 = (np.cumsum(qs, 1) < 0.6).sum(1) + 1
        rq = np.argmax(qo == np.maximum(qa, 0)[:, None], 1); rq = np.where(qa >= 0, rq, 99)
        wh = wo == ta; qh = rq < K2; hit2 = wh | qh
        def f2(pw, m, stake="eq"):
            b = m & (pw_ >= pw) & (K2 <= 2)
            if stake == "eq": inv = 100 * (1 + K2); ret = np.where(wh, tp, 0) + np.where(qh, qp, 0)
            else:
                pwm = pw_ * 3; p1 = qs[:, 0]; p2 = np.where(K2 >= 2, qs[:, 1], 0); tot = pwm + p1 + p2; B = 300.0 * (1 + K2)
                r = lambda x: np.maximum(100, np.round(B * x / tot / 100) * 100); sw, s1, s2 = r(pwm), r(p1), np.where(K2 >= 2, r(p2), 0)
                inv = sw + s1 + s2; ret = np.where(wh, tp * sw / 100, 0) + np.where(qh & (rq == 0), qp * s1 / 100, 0) + np.where(qh & (rq == 1), qp * s2 / 100, 0)
            return b.sum(), hit2[b].mean(), ret[b].sum() / inv[b].sum()
        best = None
        for pw in np.round(np.arange(0.55, 0.851, 0.01), 2):
            n, hit, roi = f2(pw, V)
            if abs(n / nd["V"] - 18) <= 1.8 and hit >= 0.88 and (best is None or roi > best[1]): best = (pw, roi)
        if best:
            n, hit, roi = f2(best[0], T); _, _, roi_p = f2(best[0], T, "prob")
            R.update(f2_pw=best[0], f2_day=round(n / nd["T"], 1), f2_hit=round(hit, 4), f2_roi=round(roi, 4), f2_roi_prob=round(roi_p, 4))
        rows.append(R)
out = pd.DataFrame(rows); out.to_csv(os.path.join(H.W, "lab_pv_eval.csv"), index=False)
pd.set_option("display.width", 250); print(out.to_string(index=False))
