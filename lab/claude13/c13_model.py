"""Claude13 の確率モデル：1着→2着→3着の条件つき多項ロジット（LightGBM、レース内ソフトマックスを自前の目的関数で学習）。
P(i,j,k) = P1(i) × P2(j | i) × P3(k | i, j)
  P1：6艇のソフトマックス
  P2：1着 i を知ったうえでの残り5艇のソフトマックス（i の特徴・i との位置関係も入力）
  P3：1着 i・2着 j を知ったうえでの残り4艇のソフトマックス
学習は実際の1着・2着を条件に使う。予想では 6×5×4=120 通りすべてを計算する。"""
import itertools, os
import numpy as np, pandas as pd, lightgbm as lgb

D = os.environ.get("C13_DATA", "")
KEY = ["date", "jcd", "rno"]
PERMS = np.array(list(itertools.permutations(range(6), 3)))  # 0始まりの枠
DROP = {"date", "rno", "toban", "finish", "finish_raw", "lane_"}
SUB = ["c", "lane", "rc_win", "rc_t2", "rc_t3", "r365_pts", "r90_pts", "x_time_dev", "x_time_rk", "x_st", "x_st_rk", "st_mean",
       "cls", "nat_win", "motor_2", "rc_makuri", "rc_sashi", "rc_nige", "x_time_adj", "m60_ex", "rt_s", "rt_s_dev", "rt_p1", "rt_t3"]


def feat_cols(X):
    return [c for c in X.columns if c not in DROP]


def load(start="2022-04-01"):
    X = pd.read_parquet(f"{D}/feat.parquet")
    if os.path.exists(f"{D}/rate.parquet"):
        rt = pd.read_parquet(f"{D}/rate.parquet"); rt["date"] = pd.to_datetime(rt.date)
        X = X.merge(rt, on=KEY + ["lane"], how="left")
        X["rt_s_rk"] = X.groupby(KEY).rt_s.rank(ascending=False)
    if os.environ.get("C13_INTRA") == "1":  # 試し：当日の前のレースの情報（本番では取っていない）
        it = pd.read_parquet(f"{D}/intra.parquet"); it["date"] = pd.to_datetime(it.date)
        X = X.merge(it, on=KEY + ["lane"], how="left")
    R = pd.read_parquet(f"{D}/race.parquet")
    X = X[X.date >= start].reset_index(drop=True); R = R[R.date >= start].reset_index(drop=True)
    assert (X[KEY].iloc[::6].reset_index(drop=True) == R[KEY]).all().all()
    assert (X.lane.to_numpy().reshape(-1, 6) == np.arange(1, 7)).all()
    t = R.tri.fillna("0-0-0").str.split("-", expand=True).astype(int) - 1
    R["y1"], R["y2"], R["y3"] = t[0].to_numpy(), t[1].to_numpy(), t[2].to_numpy()
    R["ok"] = (R.y1 >= 0) & (R.y2 >= 0) & (R.y3 >= 0) & R.tri_pay.notna()
    return X, R


def tensor(X, cols):
    A = X[cols].to_numpy(dtype=np.float32)
    return A.reshape(-1, 6, len(cols))


# ---------- 段ごとの行列 ----------
def rows1(F):
    return F.reshape(-1, F.shape[2])


# 残りの艇の中での順位・平均との差を付け足す指標（大きいほど強い。x_time・x_st は小さいほど良いので符号を反転）
RELM = [("rt_s", 1), ("rc_t2", 1), ("rc_t3", 1), ("nat_win", 1), ("r365_pts", 1), ("x_time", -1), ("x_st", -1), ("motor_2", 1)]


def among(V):
    """V:(n,m,q) 候補 m 艇の指標 → 候補の中での順位(1=最良)と平均との差"""
    W = np.where(np.isnan(V), -1e9, V)
    rk = (W[:, None, :, :] > W[:, :, None, :]).sum(2) + 1.0
    mu = np.nanmean(np.where(np.isnan(V), np.nan, V), 1, keepdims=True)
    return np.concatenate([rk, V - mu], 2).astype(np.float32)


def rows2(F, S, i, cidx, midx=None, sg=None):
    """i：レースごとの1着（0始まり, shape n）。返す行：レースごとに i 以外の5艇"""
    n = F.shape[0]
    J = np.array([[j for j in range(6) if j != a] for a in range(6)])[i]          # (n,5)
    r = np.arange(n)[:, None]
    fj = F[r, J]                                                                    # (n,5,f)
    si = np.repeat(S[np.arange(n), i][:, None, :], 5, 1)                           # (n,5,s)
    ci = F[np.arange(n), i, cidx][:, None]; cj = F[r, J, cidx]
    rel = np.stack([cj - ci, np.abs(cj - ci), (cj < ci).astype(np.float32), (np.abs(cj - ci) == 1).astype(np.float32)], 2)
    parts = [fj, si, rel]
    if midx is not None:
        V = fj[:, :, midx] * sg
        parts += [among(V), V - (F[np.arange(n), i][:, midx] * sg)[:, None, :]]
    return np.concatenate(parts, 2).reshape(n * 5, -1), J


def rows3(F, S, i, j, cidx, midx=None, sg=None):
    n = F.shape[0]
    K = np.array([[[k for k in range(6) if k not in (a, b)] if a != b else [0, 0, 0, 0] for b in range(6)] for a in range(6)])[i, j]  # (n,4)
    r = np.arange(n)[:, None]
    fk = F[r, K]
    si = np.repeat(S[np.arange(n), i][:, None, :], 4, 1); sj = np.repeat(S[np.arange(n), j][:, None, :], 4, 1)
    ci = F[np.arange(n), i, cidx][:, None]; cj = F[np.arange(n), j, cidx][:, None]; ck = F[r, K, cidx]
    rel = np.stack([ck - ci, ck - cj, np.abs(ck - ci), np.abs(ck - cj), (ck < ci).astype(np.float32), (ck < cj).astype(np.float32),
                    ((ck - ci) * (ck - cj) < 0).astype(np.float32)], 2)
    parts = [fk, si, sj, rel]
    if midx is not None:
        V = fk[:, :, midx] * sg
        parts += [among(V), V - (F[np.arange(n), j][:, midx] * sg)[:, None, :]]
    return np.concatenate(parts, 2).reshape(n * 4, -1), K


# ---------- レース内ソフトマックスの目的関数 ----------
def softmax_obj(G):
    def f(preds, data):
        y = data.get_label().reshape(-1, G)
        s = preds.reshape(-1, G)
        s = s - s.max(1, keepdims=True); p = np.exp(s); p /= p.sum(1, keepdims=True)
        w = data.get_weight()
        w = np.ones(len(p)) if w is None else w.reshape(-1, G)[:, 0]
        g = (p - y) * w[:, None]; h = np.maximum(p * (1 - p), 1e-6) * w[:, None] * (G / (G - 1))
        return g.ravel(), h.ravel()
    return f


def softmax_eval(G):
    def f(preds, data):
        y = data.get_label().reshape(-1, G); s = preds.reshape(-1, G)
        s = s - s.max(1, keepdims=True); lp = s - np.log(np.exp(s).sum(1, keepdims=True))
        return "glogloss", float(-(lp * y).sum(1).mean()), False
    return f


PARAMS = dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=5.0, max_bin=255, verbose=-1, num_threads=4, seed=1)


def fit_stage(Xtr, ytr, G, Xva=None, yva=None, rounds=3000, params=None, names=None, cat=None, seed=1):
    p = dict(PARAMS); p.update(params or {}); p["seed"] = seed; p["objective"] = softmax_obj(G)
    dtr = lgb.Dataset(Xtr, ytr, feature_name=names, categorical_feature=cat or "auto", free_raw_data=True)
    if Xva is not None:
        dva = lgb.Dataset(Xva, yva, reference=dtr, feature_name=names, categorical_feature=cat or "auto")
        m = lgb.train(p, dtr, rounds, valid_sets=[dva], feval=softmax_eval(G),
                      callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(0)])
    else:
        m = lgb.train(p, dtr, rounds)
    return m


def onehot(idx, G):
    y = np.zeros((len(idx), G), np.float32); y[np.arange(len(idx)), idx] = 1; return y.ravel()


def sm(s, G, T=1.0):
    s = s.reshape(-1, G) / T; s = s - s.max(1, keepdims=True); p = np.exp(s); return p / p.sum(1, keepdims=True)


class Chain:
    def __init__(self, cols):
        self.cols = cols; self.cidx = cols.index("c"); self.sidx = [cols.index(c) for c in SUB]
        self.jcd = cols.index("jcd")
        self.midx = [cols.index(c) for c, _ in RELM]; self.sg = np.array([g for _, g in RELM], np.float32)
        rn = ["rk_" + c for c, _ in RELM] + ["dv_" + c for c, _ in RELM]
        self.names2 = cols + ["i_" + c for c in SUB] + ["rel_dc", "rel_adc", "rel_in", "rel_adj"] + rn + ["di_" + c for c, _ in RELM]
        self.names3 = cols + ["i_" + c for c in SUB] + ["j_" + c for c in SUB] + ["r_dci", "r_dcj", "r_adci", "r_adcj", "r_ini", "r_inj", "r_btw"] + rn + ["dj_" + c for c, _ in RELM]
        self.m = [None, None, None]; self.T = [1.0, 1.0, 1.0]

    def data(self, F, R, stage):
        S = F[:, :, self.sidx]
        if stage == 1:
            return rows1(F), onehot(R.y1.to_numpy(), 6), 6
        if stage == 2:
            x, J = rows2(F, S, R.y1.to_numpy(), self.cidx, self.midx, self.sg)
            lab = (J == R.y2.to_numpy()[:, None]).astype(np.float32).ravel(); return x, lab, 5
        x, K = rows3(F, S, R.y1.to_numpy(), R.y2.to_numpy(), self.cidx, self.midx, self.sg)
        lab = (K == R.y3.to_numpy()[:, None]).astype(np.float32).ravel(); return x, lab, 4

    def names(self, stage):
        return [self.cols, self.names2, self.names3][stage - 1]

    def fit(self, Ftr, Rtr, Fva=None, Rva=None, rounds=(3000, 3000, 3000), params=None, seed=1, log=print):
        self.best = []
        for st in (1, 2, 3):
            xt, yt, G = self.data(Ftr, Rtr, st)
            if Fva is not None:
                xv, yv, _ = self.data(Fva, Rva, st)
            else:
                xv = yv = None
            m = fit_stage(xt, yt, G, xv, yv, rounds[st - 1], params, self.names(st), ["jcd"], seed)
            self.m[st - 1] = m; self.best.append(m.best_iteration or m.current_iteration())
            log(f"stage{st} rounds={self.best[-1]} " + (f"valid={m.best_score['valid_0']['glogloss']:.5f}" if xv is not None else ""))
            del xt, yt
        return self

    def predict(self, F, chunk=4000):
        """(n,120) の確率。PERMS の順"""
        out = np.zeros((F.shape[0], 120))
        for a in range(0, F.shape[0], chunk):
            f = F[a:a + chunk]; n = len(f); S = f[:, :, self.sidx]
            p1 = sm(self.m[0].predict(rows1(f), raw_score=True), 6, self.T[0])                     # (n,6)
            P2 = np.zeros((n, 6, 6)); P3 = np.zeros((n, 6, 6, 6))
            for i in range(6):
                ii = np.full(n, i)
                x, J = rows2(f, S, ii, self.cidx, self.midx, self.sg)
                p2 = sm(self.m[1].predict(x, raw_score=True), 5, self.T[1])
                P2[np.arange(n)[:, None], i, J] = p2
                for j in range(6):
                    if j == i: continue
                    jj = np.full(n, j)
                    x, K = rows3(f, S, ii, jj, self.cidx, self.midx, self.sg)
                    p3 = sm(self.m[2].predict(x, raw_score=True), 4, self.T[2])
                    P3[np.arange(n)[:, None], i, j, K] = p3
            pa, pb, pc = PERMS[:, 0], PERMS[:, 1], PERMS[:, 2]
            out[a:a + n] = p1[:, pa] * P2[:, pa, pb] * P3[:, pa, pb, pc]
        return out
