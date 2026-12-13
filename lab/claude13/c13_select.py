"""二段目（レース選び）：120通りの確率の形とレースの条件から「13点で当たる確率」を出し直す。
学習は「学習に使っていない期間の確率」（c13_oof.py）だけで行う。"""
import os
import numpy as np, pandas as pd, lightgbm as lgb
from c13_model import PERMS, KEY

CODE = PERMS[:, 0] * 36 + PERMS[:, 1] * 6 + PERMS[:, 2]
RACE_COLS = ["wind", "tail", "cross", "wave", "rcat", "lady", "rookie", "master", "mday", "hour", "month", "rno_", "ncls_a1", "air", "water"]


def shape_feats(P):
    o = np.argsort(-P, 1); ps = np.take_along_axis(P, o, 1)
    f = pd.DataFrame(index=range(len(P)))
    f["conf13"] = ps[:, :13].sum(1); f["top1"] = ps[:, 0]; f["top3"] = ps[:, :3].sum(1); f["top6"] = ps[:, :6].sum(1)
    f["p14_20"] = ps[:, 13:20].sum(1)
    f["ent"] = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)
    w = np.zeros((len(P), 6))
    for k in range(6): w[:, k] = P[:, PERMS[:, 0] == k].sum(1)
    ws = -np.sort(-w, 1)
    f["w1"] = ws[:, 0]; f["w2"] = ws[:, 1]; f["w_lane1"] = w[:, 0]
    fav = w.argmax(1)
    f["fav_lane"] = fav + 1
    # 本命が1着のときの2着の割れ方
    p2 = np.zeros((len(P), 6))
    for idx in range(120):
        a, b = PERMS[idx, 0], PERMS[idx, 1]
        m = fav == a
        p2[m, b] += P[m, idx]
    p2 = p2 / np.maximum(p2.sum(1, keepdims=True), 1e-12)
    p2s = -np.sort(-p2, 1)
    f["s1"] = p2s[:, 0]; f["s2"] = p2s[:, 1]
    # 13点に入っている1着の艇の数
    top = o[:, :13]
    f["n_first13"] = np.array([len(set(PERMS[t, 0])) for t in top])
    return f, o


def race_table(X):
    """X：艇の表（6行ずつ）→ レースごとの条件"""
    r = X.iloc[::6][KEY + [c for c in RACE_COLS if c in X.columns]].reset_index(drop=True)
    g = lambda c: X[c].to_numpy(dtype=float).reshape(-1, 6)
    r["xt_sd"] = np.nanstd(g("x_time"), 1); r["xst_sd"] = np.nanstd(g("x_st"), 1)
    r["n_moved"] = g("c_moved").sum(1); r["n_newmotor"] = np.isnan(g("motor_2")).sum(1)
    r["rt_n_min"] = np.nanmin(g("rt_n"), 1); r["rc_n_min"] = np.nanmin(g("rc_n"), 1)
    r["f_any"] = (g("f90") > 0).sum(1)
    r["c1_rcwin"] = g("rc_win")[:, 0]; r["c1_rt"] = g("rt_s_dev")[:, 0]
    return r


def meta_X(P, X):
    f, o = shape_feats(P)
    r = race_table(X)
    M = pd.concat([f, r.drop(columns=["date", "rno"])], axis=1)
    return M, o


def hit13(P, R, o=None):
    if o is None: o = np.argsort(-P, 1)
    y = (R.y1 * 36 + R.y2 * 6 + R.y3).to_numpy()
    return (CODE[o[:, :13]] == y[:, None]).any(1)


META_P = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_data_in_leaf=400, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=4, seed=7)


def fit_meta(M, y, rounds=600, params=None):
    p = dict(META_P); p.update(params or {})
    d = lgb.Dataset(M, y.astype(float), categorical_feature=["jcd"])
    return lgb.train(p, d, rounds)


def ev(ps, od, power=5.0):
    """上位13点の確率 ps・払戻の見込み od（倍率）から、その金額配分での期待回収率"""
    from c13_eval import stakes
    out = np.zeros(len(ps))
    for i in range(len(ps)):
        s = stakes(ps[i], power); out[i] = (s * ps[i] * od[i]).sum() / s.sum()
    return out


def sel_score(hitp, evr, lam):
    hitp = np.clip(hitp, 1e-6, 1 - 1e-6)
    return np.log(hitp / (1 - hitp)) + lam * np.log(evr)
