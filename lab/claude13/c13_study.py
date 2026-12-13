"""（検討用）2025年までの「学習に使っていない期間の確率」で、レース選び・金額配分の案を比べる。2026年は読まない。
各期間の評価には、その期間を除いて学んだ二段目・払戻の見込みを使う。"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from c13_eval import eligible, stakes, thr_for
from c13_freeze import oof
import c13_select as SEL, c13_payout as PAY
from c13_model import PERMS

CODE = PERMS[:, 0] * 36 + PERMS[:, 1] * 6 + PERMS[:, 2]


def run():
    P, R, X, per = oof()
    M, o = SEL.meta_X(P, X)
    y = SEL.hit13(P, R, o)
    el = eligible(X, R); ok = R.ok.to_numpy()
    periods = sorted(set(per))
    cv = np.zeros(len(P)); od = np.zeros((len(P), 13))
    for p in periods:
        tr = (per != p) & ok & el
        cv[per == p] = SEL.fit_meta(M[tr], y[tr]).predict(M[per == p])
        s = per == p
        Xtr = X[np.repeat(per != p, 6)].reset_index(drop=True)
        pm, smear = PAY.fit(P[per != p], R[per != p].reset_index(drop=True), Xtr)
        od[s], _ = PAY.predict13(pm, smear, P[s], X[np.repeat(s, 6)].reset_index(drop=True))
        print("fold", p, "smear", round(smear, 3), flush=True)
    np.savez(os.path.join(os.environ["C13_DATA"], "study_cache.npz"), cv=cv, od=od, per=per)
    ps = np.take_along_axis(P, o[:, :13], 1)
    yy = (R.y1 * 36 + R.y2 * 6 + R.y3).to_numpy()
    hitpos = CODE[o[:, :13]] == yy[:, None]
    pay = R.tri_pay.to_numpy()
    # 払戻の見込みの当たり具合（当たった目で）
    hh = hitpos & ok[:, None]
    lp_pred = np.log(od[hh]); lp_true = np.log(pay[np.where(hh)[0]] / 100)
    print("当たった目の log 払戻：予測との相関", round(np.corrcoef(lp_pred, lp_true)[0, 1], 3), "平均差", round((lp_pred - lp_true).mean(), 3))
    ev5 = np.zeros(len(P))
    for i in range(len(P)):
        s = stakes(ps[i], 5.0); ev5[i] = (s * ps[i] * od[i]).sum() / s.sum()

    def sim(sel, power=5.0, tilt=0.0):
        inv = ret = 0.0; n = 0; h = 0
        for i in np.where(sel)[0]:
            w = ps[i] if tilt == 0 else ps[i] * od[i] ** (tilt / power)
            s = stakes(w, power); inv += s.sum(); n += 1
            k = np.where(hitpos[i])[0]
            if len(k): ret += s[k[0]] / 100 * pay[i]; h += 1
        return n, h, inv, ret

    def report(name, score, **kw):
        T = [0, 0, 0.0, 0.0]; line = []
        for p in periods:
            s = per == p; days = R.date[s].nunique()
            th = thr_for(score[s & el], days, 18.0)
            r = sim(s & el & (score >= th), **kw)
            T = [a + b for a, b in zip(T, r)]
            line.append(f"{p[:7]} {r[1] / r[0]:.3f}/{r[3] / r[2]:.3f}")
        print(f"{name:28s} 計 的中 {T[1] / T[0]:.4f} 回収 {T[3] / T[2]:.4f} | " + " ".join(line), flush=True)

    conf = M.conf13.to_numpy()
    report("13点の合計（本番と同じ選び方）", conf)
    report("二段目", cv)
    lg = np.log(cv / (1 - cv)); lc = np.log(conf / (1 - conf))
    for lam in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
        report(f"二段目＋払戻見込み λ={lam}", lg + lam * np.log(ev5))
    for lam in (1.0, 2.0, 3.0, 4.0):
        report(f"13点合計＋払戻見込み λ={lam}", lc + lam * np.log(ev5))
    for lam in (2.0, 3.0):
        for pw in (5, 8):
            report(f"二段目＋見込み λ={lam}・p^{pw}", lg + lam * np.log(ev5), power=pw)


if __name__ == "__main__":
    run()
