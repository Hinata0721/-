"""本番の予想「混ぜた形」（2026-12-04〜。ユーザーの選択「13Rで入れ替えて」）。

選手を覚えるニューラルネット（Transformer＋選手の埋め込み、30回学び直して平均）と、
強さの点数（レーティング）・レースの格を足した LightGBM（1着＋2着・3着の着順ごとのモデル、9回学び直して平均）を、
3連単120通りの確率の対数で半々に混ぜる。学習は src/scripts/big_model2.py（SAVE_MODEL=1）。期間は今の本番と同じ
（学習 2022-01〜2025-06・検証 2025-07〜12。最終テスト 2026-01〜11 は確かめるだけ）。重みは work/mix/ に置く。

ニューラルネットは torch を使わず numpy で計算する（更新のたびに大きな部品を入れないため）。学習で保存した予想と一致することを
src/scripts/mix_check.py で確かめてから使う。
"""
import itertools, json, os, unicodedata
import numpy as np, pandas as pd

ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
MIXDIR = os.path.join(ROOT, "work", "mix")
RATE = ["rt_s", "rt_f", "rt_m", "rt_n", "rt_s_dev", "rt_s_rank", "rt_s_gap", "rt_f_dev", "rt_m_dev"]
FLAGS = ["g_sg", "g_g1", "g_g2", "g_g3", "rn_final", "rn_semi", "rn_fixed", "night"]
PERMS = np.array(list(itertools.permutations(range(6), 3)))
LANE_B = np.log(np.array([.5, .14, .12, .1, .06, .03]))
RCOLS = ["date", "jcd", "rno", "lane", "toban", "finish", "motor", "motor_2"]


# ---------------- 強さの点数（レーティング） ----------------
def rating_loop(f, want_rows=False):
    """big_model2.ratings と同じ計算。f：RCOLS の列（過去のレース）。
    返り値：その日の朝の値（want_rows のとき行ごと）と、最後の日の結果まで反映した点数（次の日の朝の値）"""
    f = f[RCOLS].copy().sort_values(["date", "jcd", "rno", "lane"]).reset_index(drop=True)
    tid = {t: n for n, t in enumerate(f.toban.unique())}; f["ti"] = f.toban.map(tid).astype(int)
    mk = f.jcd.astype(int) * 1000 + f.motor.fillna(0).astype(int); mid = {m: n for n, m in enumerate(mk.unique())}; f["mi"] = mk.map(mid).astype(int)
    th_s = np.zeros(len(tid)); th_f = np.zeros(len(tid)); th_m = np.zeros(len(mid)); cnt = np.zeros(len(tid))
    out = np.zeros((len(f), 4)) if want_rows else None
    f["rk"] = f.groupby(["date", "jcd", "rno"]).cumcount()
    f["race"] = f.groupby(["date", "jcd", "rno"]).ngroup()
    for d, g in f.groupby("date", sort=True):
        ix = g.index.values
        new0 = (g.motor_2.fillna(1).values <= 0)
        th_m[g.mi.values[new0]] = 0.0
        if want_rows:
            out[ix, 0] = th_s[g.ti.values]; out[ix, 1] = th_f[g.ti.values]; out[ix, 2] = th_m[g.mi.values]; out[ix, 3] = cnt[g.ti.values]
        r = g.race.values - g.race.values.min(); R = r.max() + 1; k = g.rk.values
        good = k < 6
        if not good.all():
            bad_r = np.unique(r[~good]); keep = ~np.isin(r, bad_r)
            g = g[keep]; r = r[keep]; k = k[keep]
            if not len(g): continue
        mask = np.zeros((R, 6), bool); mask[r, k] = True
        lane = np.zeros((R, 6), int); lane[r, k] = g.lane.values.clip(1, 6) - 1
        fin = np.full((R, 6), 99.0); fin[r, k] = pd.to_numeric(g.finish, errors="coerce").fillna(99).values
        TI = np.zeros((R, 6), int); TI[r, k] = g.ti.values; MI = np.zeros((R, 6), int); MI[r, k] = g.mi.values
        for th, eta, decay, I in ((th_s, 0.06, 1.0, TI), (th_f, 0.25, 0.97, TI), (th_m, 0.08, 1.0, MI)):
            s = th[I] + LANE_B[lane]
            grad = np.zeros((R, 6)); rem = mask.copy()
            for pos in (1, 2, 3):
                hit = (fin == pos) & mask
                ok = hit.any(1)
                z = np.where(rem, s, -1e9); z = z - z.max(1, keepdims=True); p = np.where(rem, np.exp(z), 0); p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
                grad += np.where(ok[:, None], hit.astype(float) - p, 0)
                rem &= ~hit
            if decay < 1: th[np.unique(I[mask])] *= decay
            np.add.at(th, I[mask], eta * grad[mask])
        np.add.at(cnt, TI[mask], 1)
    state = dict(toban=np.array(list(tid.keys())), th_s=th_s, th_f=th_f, cnt=cnt,
                 mkey=np.array(list(mid.keys())), th_m=th_m, asof=str(f.date.max())[:10], rows=len(f))
    if want_rows:
        f[["rt_s", "rt_f", "rt_m", "rt_n"]] = out; f["rt_n"] = np.log1p(f["rt_n"])
        return f[["date", "jcd", "rno", "lane", "rt_s", "rt_f", "rt_m", "rt_n"]], state
    return None, state


def history_frame(kb, bb):
    """過去のレース（成績と番組表を合わせたもの。work/features.parquet と同じ行）"""
    return bb[["date", "jcd", "rno", "lane", "toban", "motor", "motor_2"]].merge(
        kb[["date", "jcd", "rno", "lane", "toban", "finish"]], on=["date", "jcd", "rno", "lane", "toban"], how="inner")


def rating_state(kb, bb, day, cache=None):
    """day の朝の点数。計算に約1分かかるので、同じ履歴なら work/mix/rating_state.npz を使う"""
    cache = cache or os.path.join(MIXDIR, "rating_state.npz")
    h = history_frame(kb[kb.date < day], bb[bb.date < day])
    asof, rows = str(h.date.max())[:10], len(h)
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if str(z["asof"]) == asof and int(z["rows"]) == rows:
            return {k: z[k] for k in z.files}
    _, st = rating_loop(h)
    try:
        np.savez(cache, **st)
    except Exception as e:
        print("WARN rating cache", e)
    return st


def add_rating_feats(df, st):
    """その日のレース（6艇ずつ）に点数を付け、レース内の差・順位を足す（big_model2.load と同じ）"""
    ti = pd.Series(np.arange(len(st["toban"])), index=st["toban"])
    mi = pd.Series(np.arange(len(st["mkey"])), index=st["mkey"])
    t = ti.reindex(df["toban"].values).values
    m = mi.reindex((df["jcd"].astype(int) * 1000 + df["motor"].fillna(0).astype(int)).values).values
    hasT, hasM = ~np.isnan(t), ~np.isnan(m)
    t = np.nan_to_num(t).astype(int); m = np.nan_to_num(m).astype(int)
    df = df.copy()
    df["rt_s"] = np.where(hasT, st["th_s"][t], 0.0); df["rt_f"] = np.where(hasT, st["th_f"][t], 0.0)
    df["rt_n"] = np.log1p(np.where(hasT, st["cnt"][t], 0.0))
    df["rt_m"] = np.where(hasM & (df["motor_2"].fillna(1).values > 0), st["th_m"][m], 0.0)
    key = ["date", "jcd", "rno"]; g = df.groupby(key)
    df["rt_s_dev"] = df["rt_s"] - g["rt_s"].transform("mean")
    df["rt_s_rank"] = g["rt_s"].rank(ascending=False, method="min")
    mx = g["rt_s"].transform("max"); sec = g["rt_s"].transform(lambda s: s.nlargest(2).iloc[-1])
    df["rt_s_gap"] = np.where(df["rt_s"] >= mx, df["rt_s"] - sec, df["rt_s"] - mx)
    df["rt_f_dev"] = df["rt_f"] - g["rt_f"].transform("mean")
    df["rt_m_dev"] = df["rt_m"] - g["rt_m"].transform("mean")
    return df


def flags(df):
    """レースの格（SG〜G3）・優勝戦／準優・進入固定・ナイター（big_model2.flags と同じ）"""
    df = df.copy()
    t = df["title"].fillna("").map(lambda s: unicodedata.normalize("NFKC", s).upper().replace("Ⅰ", "I").replace("Ⅱ", "II").replace("Ⅲ", "III"))
    df["g_sg"] = t.str.contains("SG").astype(float)
    df["g_g3"] = t.str.contains("GIII|G3").astype(float)
    df["g_g2"] = (t.str.contains("GII|G2") & (df["g_g3"] == 0)).astype(float)
    df["g_g1"] = (t.str.contains("GI|G1") & (df["g_g2"] == 0) & (df["g_g3"] == 0)).astype(float)
    rn = df["race_name"].fillna("").map(lambda s: unicodedata.normalize("NFKC", s))
    df["rn_final"] = (rn.str.contains("優勝戦") & ~rn.str.contains("準優")).astype(float)
    df["rn_semi"] = rn.str.contains("準優").astype(float)
    df["rn_fixed"] = rn.str.contains("進入固定").astype(float)
    df["night"] = (df["deadline"].fillna("00:00").str.slice(0, 2).apply(lambda s: int(s) if s.isdigit() else 0) >= 17).astype(float)
    return df


# ---------------- ニューラルネット（numpy で計算） ----------------
def _erf(x):
    try:
        from scipy.special import erf
        return erf(x)
    except Exception:
        import math
        return np.vectorize(math.erf)(x)

def _gelu(x): return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))

def _ln(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b

def _lsm(z, axis):
    mx = z.max(axis, keepdims=True); return z - mx - np.log(np.exp(z - mx).sum(axis, keepdims=True))

def nn_forward(P, X, lane, jcd, tb, NL, nhead=4):
    """学習時の Net（Transformer、post-norm、GELU）と同じ計算。返り値 (B,6,3)"""
    lin = lambda x, n: x @ P[n + ".weight"].T + P[n + ".bias"]
    h = lin(_gelu(lin(X, "inp.0")), "inp.2") + P["lane.weight"][lane] + P["ven.weight"][jcd][:, None, :]
    if P["rac.weight"].shape[0] > 1: h = h + P["rac.weight"][tb]
    B, S, D = h.shape; hd = D // nhead
    for l in range(NL):
        p = f"enc.layers.{l}."
        qkv = h @ P[p + "self_attn.in_proj_weight"].T + P[p + "self_attn.in_proj_bias"]
        q, k, v = (qkv[..., i * D:(i + 1) * D].reshape(B, S, nhead, hd).transpose(0, 2, 1, 3) for i in range(3))
        a = q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd); a = np.exp(_lsm(a, -1))
        o = (a @ v).transpose(0, 2, 1, 3).reshape(B, S, D)
        o = o @ P[p + "self_attn.out_proj.weight"].T + P[p + "self_attn.out_proj.bias"]
        h = _ln(h + o, P[p + "norm1.weight"], P[p + "norm1.bias"])
        ff = lin(_gelu(lin(h, p + "linear1")), p + "linear2")
        h = _ln(h + ff, P[p + "norm2.weight"], P[p + "norm2.bias"])
    return lin(_gelu(lin(h, "head.0")), "head.2")

def nn_combos(o):
    """(B,6,3) → 3連単120通りの確率の対数と1着確率（学習時の combos と同じ）"""
    i, j, k = PERMS.T; ar = np.arange(6)
    L1 = _lsm(o[..., 0], 1)
    e2 = np.repeat(o[:, None, :, 1], 6, 1).copy(); e2[:, ar, ar] = -1e9; L2 = _lsm(e2, 2)
    e3 = np.broadcast_to(o[:, None, None, :, 2], (len(o), 6, 6, 6)).copy()
    e3[:, ar, :, ar] = -1e9; e3[:, :, ar, ar] = -1e9; L3 = _lsm(e3, 3)
    return L1[:, i] + L2[:, i, j] + L3[:, i, j, k], np.exp(L1)

def nn_inputs(df, meta):
    fx = meta["fx"]; n = len(df) // 6
    Xf = df[fx].to_numpy(np.float64).reshape(n, 6, len(fx))
    X = Xf[:, :, meta["num_idx"]]
    mu, sd = np.array(meta["mu"]), np.array(meta["sd"])
    miss = np.isnan(X)
    X = np.clip(np.nan_to_num((X - mu) / sd, nan=0.0), -6, 6)
    X = np.concatenate([X, miss[:, :, meta["mcol"]].astype(np.float64)], 2)
    jcd = df["jcd"].to_numpy().reshape(n, 6)[:, 0].astype(int)
    lut = {t: i + 1 for i, t in enumerate(meta["keep"])}
    tb = np.array([lut.get(int(t), 0) for t in df["toban"].to_numpy()]).reshape(n, 6)
    return X, jcd, tb


# ---------------- 読み込みと予想 ----------------
def load(d=MIXDIR):
    cfg = json.load(open(f"{d}/mix_config.json"))
    meta = json.load(open(f"{d}/nn_meta.json"))
    nn = []
    for s in cfg["nn_seeds"]:
        z = np.load(f"{d}/nn_seed{s}.npz"); nn.append({k: z[k].astype(np.float64) for k in z.files})
    import lightgbm as lgb
    gb = []
    for s in cfg["gbm_seeds"]:
        j = json.load(open(f"{d}/gbm_seed{s}.json"))
        def bst(nm):
            fn = f"{d}/gbm_seed{s}_{nm}.txt"
            if os.path.exists(fn + ".gz"):
                import gzip
                return lgb.Booster(model_str=gzip.open(fn + ".gz", "rt").read())
            return lgb.Booster(model_file=fn)
        gb.append(dict(win=bst("win"), m2=bst("m2"), m3=bst("m3"), **j))
    return dict(cfg=cfg, meta=meta, nn=nn, gb=gb)

def predict(df, M, parts=False):
    """df：その日のレース（6艇ずつ、艇番の順）に FEATS_V3＋RATE＋FLAGS がそろったもの。
    返り値：1着確率 (n,6)、3連単120通りの確率 (n,120)。parts のとき2つのモデルそれぞれの確率も返す"""
    import big_model as BM
    meta = M["meta"]; n = len(df) // 6
    X, jcd, tb = nn_inputs(df, meta); lane = np.tile(np.arange(6), (n, 1))
    Ln, Wn = [], []
    for P in M["nn"]:
        L, Wp = nn_combos(nn_forward(P, X, lane, jcd, tb, meta["NL"]))
        Ln.append(np.log(np.clip(np.exp(L), 1e-12, 1))); Wn.append(Wp)
    Cn = np.exp(np.mean(Ln, 0)); Cn /= Cn.sum(1, keepdims=True); Wn = np.mean(Wn, 0)
    Lg, Wg = [], []
    ix = np.arange(n)
    for g in M["gb"]:
        fx = g["fx"]
        raw = g["win"].predict(df[fx]).reshape(-1, 6); W1 = raw / raw.sum(1, keepdims=True)
        Xf = df[fx].to_numpy(np.float32).reshape(n, 6, len(fx)); Xc = df[g["ctx"]].to_numpy(np.float32).reshape(n, 6, len(g["ctx"]))
        P2, P3 = BM.cond_predict(g["m2"], g["m3"], Xf, Xc, ix)
        Ce = BM.cond_combo(W1, P2, P3, g["a"], g["b"])
        Lg.append(np.log(np.clip(Ce, 1e-12, 1))); Wg.append(W1)
    Cg = np.exp(np.mean(Lg, 0)); Cg /= Cg.sum(1, keepdims=True); Wg = np.mean(Wg, 0)
    w = M["cfg"].get("w_nn", 0.5)
    S = w * np.log(np.clip(Cn, 1e-9, 1)) + (1 - w) * np.log(np.clip(Cg, 1e-9, 1))
    S -= S.max(1, keepdims=True); C = np.exp(S); C /= C.sum(1, keepdims=True)
    Wm = (Wn + Wg) / 2
    return (Wm, C, dict(Cn=Cn, Cg=Cg, Wn=Wn, Wg=Wg)) if parts else (Wm, C)
