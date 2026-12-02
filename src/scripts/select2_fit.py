import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""⑤ レース選びの二段目の係数を作り直す（検証期間 2025-07〜12 のみで決める）。最終テストの数字も表示する。
入力：data/model_v16_predictions_{valid,test}_all_races.csv（v1.6の1着確率）、data/results_all_races.csv.gz（風速・払戻）
出力：work/select2.json。使い方：python src/scripts/select2_fit.py（numpy・pandasのみ、数分）"""
import datetime as dt, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
from select2 import PERMS, _lsm, _E, cond_probs, features, FEATS
CFG = json.load(open(f"{ROOT}/work/engine_config.json"))
CODE = {tuple(p): n for n, p in enumerate(PERMS)}

def load(nm):
    p = pd.read_csv(f"{ROOT}/data/model_v16_predictions_{nm}_all_races.csv"); p = p[p.valid == True]
    r = pd.read_csv(f"{ROOT}/data/results_all_races.csv.gz")[["date", "jcd", "rno", "wind"]]
    p = p.merge(r, on=["date", "jcd", "rno"], how="left")
    p = p[p.tri.str.count("-") == 2].reset_index(drop=True)
    W = np.stack(p.win_probs.apply(json.loads).values).astype(float)
    tri = np.array([[int(v) - 1 for v in t.split("-")] for t in p.tri])
    return p, W / W.sum(1, keepdims=True), tri

def pl(W, a, b):
    Wa, Wb = W ** a, W ** b; i, j, k = PERMS.T
    return W[:, i] * Wa[:, j] / (Wa.sum(1, keepdims=True) - Wa[:, i]) * Wb[:, k] / (Wb.sum(1, keepdims=True) - Wb[:, i] - Wb[:, j])

def fit_cond(W, tri, iters=400, lr=0.05, reg=1e-3):
    LW = np.log(np.clip(W, 1e-6, 1)); N = len(LW); n = np.arange(N); i, j, k = tri.T
    p = [1.0, np.zeros(6), CFG["a"], np.zeros((6, 6)), CFG["b"], np.zeros((6, 6)), np.zeros((6, 6))]
    p = [np.array(x, float) for x in p]; m = [np.zeros_like(x) for x in p]; v = [np.zeros_like(x) for x in p]
    for it in range(1, iters + 1):
        g, c, a2, T2, a3, T3a, T3b = p
        s1 = g * LW + c[None]; s2 = np.where(_E[None], -np.inf, a2 * LW[:, None, :] + T2[None])
        s3 = a3 * LW[:, None, None, :] + T3a[None, :, None, :] + T3b[None, None, :, :]
        s3 = np.where((_E[:, None, :] | _E[None, :, :])[None], -np.inf, s3)
        P1, P2, P3 = np.exp(_lsm(s1)), np.nan_to_num(np.exp(_lsm(s2))[n, i]), np.nan_to_num(np.exp(_lsm(s3))[n, i, j])
        G = [np.zeros_like(x) for x in p]; oh = np.zeros((N, 6))
        G[0] = (LW[n, i] - (P1 * LW).sum(1)).sum() / N
        oh[:] = 0; oh[n, i] = 1; G[1] = (oh - P1).sum(0) / N - reg * c
        G[2] = (LW[n, j] - (P2 * LW).sum(1)).sum() / N
        oh[:] = 0; oh[n, j] = 1; gT = np.zeros((6, 6)); np.add.at(gT, i, oh - P2); G[3] = gT / N - reg * T2
        G[4] = (LW[n, k] - (P3 * LW).sum(1)).sum() / N
        oh[:] = 0; oh[n, k] = 1; d = oh - P3
        ga = np.zeros((6, 6)); np.add.at(ga, i, d); gb = np.zeros((6, 6)); np.add.at(gb, j, d)
        G[5] = ga / N - reg * T3a; G[6] = gb / N - reg * T3b
        for q in range(7):
            m[q] = 0.9 * m[q] + 0.1 * G[q]; v[q] = 0.999 * v[q] + 0.001 * G[q] ** 2
            p[q] = p[q] + lr * (m[q] / (1 - 0.9 ** it)) / (np.sqrt(v[q] / (1 - 0.999 ** it)) + 1e-8)
    g, c, a2, T2, a3, T3a, T3b = p
    return dict(g=float(g), c=c.tolist(), a2=float(a2), T2=T2.tolist(), a3=float(a3), T3a=T3a.tolist(), T3b=T3b.tolist())

def logit_fit(X, y, l2=1.0, it=25):
    X = np.c_[np.ones(len(X)), X]; b = np.zeros(X.shape[1])
    for _ in range(it):
        q = 1 / (1 + np.exp(-(X @ b))); g = X.T @ (y - q) - l2 * b
        H = (X * (q * (1 - q))[:, None]).T @ X + l2 * np.eye(X.shape[1]); b += np.linalg.solve(H, g)
    return b

def outcome(C, tri, pay):
    o = np.argsort(-C, 1)[:, :12]; ti = np.array([CODE[tuple(t)] for t in tri])
    hit = (o == ti[:, None]).any(1); return hit, np.where(hit, pay, 0.0)

def thr_for(s, hit, target=0.80):
    o = np.argsort(-s); h = np.cumsum(hit[o]) / np.arange(1, len(o) + 1)
    return float(s[o][np.where(h >= target)[0].max()])

def summ(sel, hit, ret, days):
    n = int(sel.sum()); return dict(races=n, per_day=round(n / days, 2), hit=round(float(hit[sel].mean()), 4), roi_flat=round(float(ret[sel].sum() / (1200 * n)), 4))

def main():
    pv, Wv, tv = load("valid"); pt, Wt, tt = load("test")
    Cv, Ct = pl(Wv, CFG["a"], CFG["b"]), pl(Wt, CFG["a"], CFG["b"])
    hv, rv = outcome(Cv, tv, pv.tri_pay.values); ht, rt = outcome(Ct, tt, pt.tri_pay.values)
    elv, elt = (pv.wind <= 4).values, (pt.wind <= 4).values
    fA = (pd.to_datetime(pv.date).dt.month <= 9).values
    # 検証期間を前半・後半に分けて互いに当てはめた点数で基準を決め（見込みが甘くならないように）、係数は検証期間全体で作る
    sv = np.zeros(len(pv)); Fall = features(Wv, Cv, cond_probs(Wv, fit_cond(Wv, tv)))
    mu, sd = Fall.mean(0), Fall.std(0) + 1e-9
    for tr, te in [(fA, ~fA), (~fA, fA)]:
        cp = fit_cond(Wv[tr], tv[tr]); F = (features(Wv, Cv, cond_probs(Wv, cp)) - mu) / sd
        b = logit_fit(F[tr], hv[tr].astype(float)); sv[te] = np.c_[np.ones(te.sum()), F[te]] @ b
    thr = thr_for(np.where(elv, sv, -99), hv)
    cond = fit_cond(Wv, tv); F = (features(Wv, Cv, cond_probs(Wv, cond)) - mu) / sd
    coef = logit_fit(F, hv.astype(float))
    st = np.c_[np.ones(len(pt)), (features(Wt, Ct, cond_probs(Wt, cond)) - mu) / sd] @ coef
    out = dict(rule="⑤ レース選びの二段目（ライブ並行記録のみ）", fixed="2026-12-02", made=dt.date.today().isoformat(),
               feats=FEATS, mu=mu.tolist(), sd=sd.tolist(), coef=coef.tolist(), thr=thr, cond=cond, max_wind=CFG.get("max_wind", 4),
               valid=summ(elv & (sv >= thr), hv, rv, pv.date.nunique()), test=summ(elt & (st >= thr), ht, rt, pt.date.nunique()),
               note="valid は前半・後半を互いに当てはめた点数。test は係数を検証期間全体で作って1回だけ当てはめた数字（探索期間なので参考）。回収は100円均等")
    json.dump(out, open(f"{ROOT}/work/select2.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("thr", "valid", "test")}, ensure_ascii=False))

if __name__ == "__main__":
    main()
