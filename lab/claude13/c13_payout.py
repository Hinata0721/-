"""払戻の見込み（オッズは使わない）：過去の当たり目の払戻から「その目がいくらつきそうか」を学ぶ。
観測できるのは当たった目の払戻だけなので、当たりやすい目ほど多く見える偏りを 1/確率 の重みで直す
（買う13点の範囲だけで学ぶので重みは大きくなりすぎない）。
使い道：レース選びで「当たる確率」と並べて「払戻の見込み」も見る／金額配分を少し傾ける。"""
import numpy as np, pandas as pd, lightgbm as lgb
from c13_model import PERMS

CODE = PERMS[:, 0] * 36 + PERMS[:, 1] * 6 + PERMS[:, 2]
BOAT = ["cls", "nat_win", "rt_s_dev", "rc_win", "x_time_dev", "motor_2", "c"]


def combo_feats(P, o, X, idx_rows, cidx):
    """o：各レースの上位13点の並び（n,13）。idx_rows：(レース番号, 13点の何番目) の組 → 特徴の表"""
    r, k = idx_rows
    ci = o[r, k]
    p = P[r, ci]
    ps = np.take_along_axis(P, o, 1)
    a, b, c = PERMS[ci, 0], PERMS[ci, 1], PERMS[ci, 2]
    f = pd.DataFrame(dict(lp=np.log(p), rank=k, lp_top=np.log(ps[r, 0]), conf13=ps[r, :13].sum(1),
                          a=a + 1, b=b + 1, c=c + 1))
    B = X[BOAT].to_numpy(dtype=float).reshape(-1, 6, len(BOAT))
    for j, nm in enumerate(BOAT):
        f["a_" + nm] = B[r, a, j]; f["b_" + nm] = B[r, b, j]; f["c_" + nm] = B[r, c, j]
    f["jcd"] = X.jcd.to_numpy()[::6][r]
    f["rcat"] = X.rcat.to_numpy()[::6][r] if "rcat" in X else 0
    return f


PP = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=4, seed=3)


def fit(P, R, X, rounds=800):
    """当たった目が上位13点に入ったレースだけで学ぶ。目的：log(払戻/100)、重み 1/p"""
    o = np.argsort(-P, 1)[:, :13]
    y = (R.y1 * 36 + R.y2 * 6 + R.y3).to_numpy()
    hit = CODE[o] == y[:, None]
    r, k = np.where(hit & R.ok.to_numpy()[:, None])
    f = combo_feats(P, o, X, (r, k), None)
    t = np.log(R.tri_pay.to_numpy()[r] / 100.0)
    w = 1.0 / np.exp(f.lp.to_numpy())
    m = lgb.train(PP, lgb.Dataset(f, t, weight=w / w.mean(), categorical_feature=["jcd"]), rounds)
    resid = t - m.predict(f)
    smear = float(np.average(np.exp(resid), weights=w))  # log の予測を金額に戻すときの補正
    return m, smear


def predict13(m, smear, P, X):
    """各レースの上位13点の払戻の見込み（倍率）(n,13)"""
    o = np.argsort(-P, 1)[:, :13]
    n = len(P)
    r = np.repeat(np.arange(n), 13); k = np.tile(np.arange(13), n)
    f = combo_feats(P, o, X, (r, k), None)
    return (np.exp(m.predict(f)) * smear).reshape(n, 13), o
