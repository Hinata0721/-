"""大型更新の再検証（2026-12-03、ユーザーの依頼：「もっといいモデルはないか再度検証」）。手動のワークフロー big_model2.yml から動かす。

1回目（big_model.py）で一番よかったのはニューラルネット（Transformer）。ここでは、まだ試していない作り方を足して比べる。
  ・選手の強さの点数（レーティング）：過去のレースの着順から、選手ごと・モーターごとの強さを日ごとに更新した点数
    （その日より前のレースだけで計算。ゆっくり動く点数と、最近の調子を映す速く動く点数）
  ・レースの格（SG〜一般）・優勝戦／準優・進入固定・ナイター
  ・選手そのものを覚える仕組み（選手ごとの埋め込み。ニューラルネットだけ）
VARIANT（ワークフローの入力）で1つずつ動かし、結果は big-model2-<VARIANT> ブランチへ:
  nn      : 1回目のニューラルネットと同じ（比べる基準。120通りの確率をすべて保存）
  nn_rate : ＋レーティング・レースの格など
  nn_emb  : ＋レーティング・レースの格など＋選手の埋め込み
  gbm_rate: LightGBM（1着）＋着順ごとの LightGBM（2着・3着）を、レーティング・レースの格などを足して学習し直したもの
期間は本番と同じ（学習 2022-01〜2025-06、検証 2025-07〜12、最終テスト 2026-01〜11）。予想の記録は使わない。本番は変えない。
"""
import datetime as dt, json, os, sys, time, unicodedata
import numpy as np, pandas as pd

ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import big_model as BM
from big_model import PERMS, CTX, llc, llw, metrics, log, pl

W = BM.W; OUT = os.path.join(W, "model_big")
TRAIN_FROM, VALID_FROM, TEST_FROM, TEST_TO = BM.TRAIN_FROM, BM.VALID_FROM, BM.TEST_FROM, BM.TEST_TO
# 期間をずらした確認（FOLD）：学習の始まりは同じ 2022-01（前へは広げない）で、学習の終わりを早めて、その後の半年を検証・次の半年をテストにする
FOLDS = {"main": (VALID_FROM, TEST_FROM, TEST_TO), "A": ("2024-07-01", "2025-01-01", "2025-06-30"), "B": ("2025-01-01", "2025-07-01", "2025-12-31"),
         # C（2026-12-07、ユーザー「今のやつって2023からとってるんじゃないの」）：学習を2025-09まで延ばし、2025-10〜12を検証にした本番の作り方。混ぜた形と同じデータ量で比べるため
         "C": ("2025-10-01", "2026-01-01", "2026-11-30"),
         # W2・W3（2026-12-07、ユーザー「2022から2026まで」）：3か月ずつ先へずらす確認。学習は検証の前まで、検証3か月、その次の3か月で採点
         "W2": ("2026-01-01", "2026-04-01", "2026-06-30"),
         "W3": ("2026-04-01", "2026-07-01", "2026-11-30"),
         # L（2026-12-07、ユーザー「2022から2026までちゃんと学ばせて…本採用するかの判断を」）：実際に動かす用の候補。学習 2022-01〜2026-08、検証 2026-09〜11
         "L": ("2026-09-01", "2026-12-01", "2026-12-31")}
VALID_FROM, TEST_FROM, TEST_TO = FOLDS[os.environ.get("FOLD", "main")]
# 学習に使う量を変える確認（2026-12-06、ユーザー「学習量を変えて試して」）：学習の始まりだけ遅らせる。空なら 2022-01 から
TRAIN_FROM = os.environ.get("TRAIN_FROM") or TRAIN_FROM
# 古い年を軽くする確認（2027-01-02、ユーザー「足して試して」）：OLD_BEFORE より前のレースの重み
OLD_W = float(os.environ.get("OLD_W") or 1.0); OLD_BEFORE = os.environ.get("OLD_BEFORE") or "2022-01-01"
SAVE = os.environ.get("SAVE_MODEL") == "1"   # 本番用にモデルを保存する（mix の学習。work/model_big/models）
RATE = ["rt_s", "rt_f", "rt_m", "rt_n", "rt_s_dev", "rt_s_rank", "rt_s_gap", "rt_f_dev", "rt_m_dev"]
FLAGS = ["g_sg", "g_g1", "g_g2", "g_g3", "rn_final", "rn_semi", "rn_fixed", "night"]

def ratings(full):
    """選手（遅い・速い）とモーターの強さ。その日の朝の値を返し、その日のレースが終わってから更新する（同じ日の結果は使わない）。
    更新は着順の上位3着までの Plackett-Luce の勾配（強さ＝点数＋枠の有利さ）。"""
    f = full[["date", "jcd", "rno", "lane", "toban", "finish", "motor", "motor_2"]].copy()
    f = f.sort_values(["date", "jcd", "rno", "lane"]).reset_index(drop=True)
    tid = {t: n for n, t in enumerate(f.toban.unique())}; f["ti"] = f.toban.map(tid).astype(int)
    mk = f.jcd.astype(int) * 1000 + f.motor.fillna(0).astype(int); mid = {m: n for n, m in enumerate(mk.unique())}; f["mi"] = mk.map(mid).astype(int)
    th_s = np.zeros(len(tid)); th_f = np.zeros(len(tid)); th_m = np.zeros(len(mid)); cnt = np.zeros(len(tid))
    lane_b = np.log(np.array([.5, .14, .12, .1, .06, .03]))
    out_s = np.zeros(len(f)); out_f = np.zeros(len(f)); out_m = np.zeros(len(f)); out_n = np.zeros(len(f))
    skipped, days = [0], [0]
    f["rk"] = f.groupby(["date", "jcd", "rno"]).cumcount()
    f["race"] = f.groupby(["date", "jcd", "rno"]).ngroup()
    for d, g in f.groupby("date", sort=True):
        ix = g.index.values
        new0 = (g.motor_2.fillna(1).values <= 0)
        th_m[g.mi.values[new0]] = 0.0                                    # 新モーター（2連率0.00）は点数をはじめから
        out_s[ix] = th_s[g.ti.values]; out_f[ix] = th_f[g.ti.values]; out_m[ix] = th_m[g.mi.values]; out_n[ix] = cnt[g.ti.values]
        r = g.race.values - g.race.values.min(); R = r.max() + 1; k = g.rk.values
        good = k < 6
        if not good.all():
            bad_r = np.unique(r[~good]); keep = ~np.isin(r, bad_r); skipped[0] += len(bad_r)
            g = g[keep]; r = r[keep]; k = k[keep]
            if not len(g): continue
        days[0] += 1
        mask = np.zeros((R, 6), bool); mask[r, k] = True
        lane = np.zeros((R, 6), int); lane[r, k] = g.lane.values.clip(1, 6) - 1
        fin = np.full((R, 6), 99.0); fin[r, k] = pd.to_numeric(g.finish, errors="coerce").fillna(99).values
        TI = np.zeros((R, 6), int); TI[r, k] = g.ti.values; MI = np.zeros((R, 6), int); MI[r, k] = g.mi.values
        for th, eta, decay, I in ((th_s, 0.06, 1.0, TI), (th_f, 0.25, 0.97, TI), (th_m, 0.08, 1.0, MI)):
            s = th[I] + lane_b[lane]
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
    f["rt_s"], f["rt_f"], f["rt_m"], f["rt_n"] = out_s, out_f, out_m, np.log1p(out_n)
    log(f"ratings: days {days[0]} skipped races {skipped[0]} rt_s sd {out_s.std():.3f} rt_f sd {out_f.std():.3f} rt_m sd {out_m.std():.3f}")
    return f[["date", "jcd", "rno", "lane", "rt_s", "rt_f", "rt_m", "rt_n"]]

def flags(df):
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

def load():
    import features as F
    feats = list(F.FEATS_V3)
    full = pd.read_parquet(f"{W}/features.parquet")
    full = full[full.date <= TEST_TO]
    log("ratings"); rt = ratings(full); log("ratings done")
    key = ["date", "jcd", "rno"]
    df = full[full.date >= TRAIN_FROM]
    ok = (df.groupby(key)["lane"].transform("size") == 6) & (df.groupby(key)["ex_time"].transform("count") == 6)
    df = df[ok].merge(rt, on=key + ["lane"], how="left").sort_values(key + ["lane"]).reset_index(drop=True)
    g = df.groupby(key)
    df["rt_s_dev"] = df["rt_s"] - g["rt_s"].transform("mean")
    df["rt_s_rank"] = g["rt_s"].rank(ascending=False, method="min")
    mx = g["rt_s"].transform("max"); sec = g["rt_s"].transform(lambda s: s.nlargest(2).iloc[-1])
    df["rt_s_gap"] = np.where(df["rt_s"] >= mx, df["rt_s"] - sec, df["rt_s"] - mx)
    df["rt_f_dev"] = df["rt_f"] - g["rt_f"].transform("mean")
    df["rt_m_dev"] = df["rt_m"] - g["rt_m"].transform("mean")
    df = flags(df)
    df["win"] = (df["finish"] == 1).astype(int)
    races = df.iloc[::6][key + ["tri"]].reset_index(drop=True)
    y = np.full((len(races), 3), -1)
    for n, t in enumerate(races["tri"]):
        if isinstance(t, str) and t.count("-") == 2:
            a = [int(x) - 1 for x in t.split("-")]
            if len(set(a)) == 3 and all(0 <= x < 6 for x in a): y[n] = a
    races["ci"] = [BM.LUT.get(tuple(r), -1) if r[0] >= 0 else -1 for r in y]
    part = np.where(races.date < VALID_FROM, 0, np.where(races.date < TEST_FROM, 1, 2))
    return df, feats, races, y, part

def nn_fit_predict(Xf, num_idx, jcd, y, part, toban=None, seeds=(1, 2, 3), D=64, NL=3, save=None, rw=None):
    import torch, torch.nn as nn
    torch.set_num_threads(os.cpu_count())
    X = Xf[:, :, num_idx].astype(np.float32)
    trm = part == 0
    mu = np.nanmean(X[trm].reshape(-1, X.shape[2]), 0); sd = np.nanstd(X[trm].reshape(-1, X.shape[2]), 0) + 1e-6
    miss = np.isnan(X).astype(np.float32)
    X = np.nan_to_num((X - mu) / sd, nan=0.0).clip(-6, 6)
    mcol = np.where(miss[trm].reshape(-1, X.shape[2]).mean(0) > 0.001)[0]
    X = np.concatenate([X, miss[:, :, mcol]], 2).astype(np.float32)
    lane = np.tile(np.arange(6), (len(X), 1))
    RWt = torch.tensor(rw if rw is not None else np.ones(len(X)), dtype=torch.float32)
    Xt = torch.tensor(X); Jt = torch.tensor(jcd.astype(np.int64)); Lt = torch.tensor(lane); Yt = torch.tensor(np.maximum(y, 0))
    keep = np.zeros(0, np.int64)
    if toban is not None:                                            # 学習期間に30走以上ある選手だけ固有の番号（ほかは0）
        tv, tc = np.unique(toban[trm].ravel(), return_counts=True); keep = tv[tc >= 30]
        lut = {t: n + 1 for n, t in enumerate(keep)}
        TB = np.vectorize(lambda t: lut.get(t, 0))(toban).astype(np.int64); nR = len(keep) + 1
        Tt = torch.tensor(TB); log(f"nn: racers with own embedding {len(keep)}")
    else:
        Tt = torch.zeros_like(Lt); nR = 1

    class Net(nn.Module):
        def __init__(s, f, d=D):
            super().__init__()
            s.inp = nn.Sequential(nn.Linear(f, d), nn.GELU(), nn.Linear(d, d))
            s.lane = nn.Embedding(6, d); s.ven = nn.Embedding(25, d); s.rac = nn.Embedding(nR, d)
            nn.init.normal_(s.rac.weight, std=0.01)
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, activation="gelu"), NL)
            s.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        def forward(s, x, l, j, t):
            h = s.inp(x) + s.lane(l) + s.ven(j)[:, None, :] + (s.rac(t) if nR > 1 else 0)
            return s.head(s.enc(h))

    def nll(o, yy):
        b = torch.arange(len(yy)); s1, s2, s3 = o[..., 0], o[..., 1], o[..., 2]
        l1 = torch.log_softmax(s1, 1)[b, yy[:, 0]]
        m2 = torch.zeros_like(s2); m2[b, yy[:, 0]] = -1e9
        l2 = torch.log_softmax(s2 + m2, 1)[b, yy[:, 1]]
        m3 = m2.clone(); m3[b, yy[:, 1]] = -1e9
        l3 = torch.log_softmax(s3 + m3, 1)[b, yy[:, 2]]
        return -(l1 + l2 + l3)

    def combos(o):
        i, j, k = (torch.tensor(PERMS[:, t]) for t in range(3))
        s1, s2, s3 = o[..., 0], o[..., 1], o[..., 2]
        L1 = torch.log_softmax(s1, 1)
        e2 = s2[:, None, :].expand(-1, 6, -1).clone(); e2[:, torch.arange(6), torch.arange(6)] = -1e9
        L2 = torch.log_softmax(e2, 2)
        e3 = s3[:, None, None, :].expand(-1, 6, 6, -1).clone(); ar = torch.arange(6)
        e3[:, ar, :, ar] = -1e9; e3[:, :, ar, ar] = -1e9
        L3 = torch.log_softmax(e3, 3)
        return torch.exp(L1[:, i] + L2[:, i, j] + L3[:, i, j, k])

    if save:                                                         # 本番用に保存（2026-12-04）：入力の整え方と選手の番号
        os.makedirs(save["dir"], exist_ok=True)
        json.dump(dict(fx=save["fx"], num_idx=[int(i) for i in num_idx], mu=mu.tolist(), sd=sd.tolist(), mcol=mcol.tolist(),
                       keep=[int(t) for t in keep], D=D, NL=NL, nR=int(nR)), open(f"{save['dir']}/nn_meta.json", "w"))
    lab = (y[:, 0] >= 0)
    tri = np.where((part == 0) & lab)[0]; vai = np.where((part == 1) & lab)[0]
    allC, allW = [], []
    for sd_ in seeds:
        torch.manual_seed(sd_); rng = np.random.default_rng(sd_)
        net = Net(X.shape[2]); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
        best, bstate, bad = 1e9, None, 0
        for ep in range(30):
            net.train(); perm = rng.permutation(tri)
            for s in range(0, len(perm), 512):
                b = torch.tensor(perm[s:s + 512])
                wb = RWt[b]; loss = (nll(net(Xt[b], Lt[b], Jt[b], Tt[b]), Yt[b]) * wb).sum() / wb.sum()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            net.eval()
            with torch.no_grad():
                v = sum(nll(net(Xt[b], Lt[b], Jt[b], Tt[b]), Yt[b]).sum().item()
                        for b in (torch.tensor(vai[s:s + 4096]) for s in range(0, len(vai), 4096))) / len(vai)
            log(f"nn seed{sd_} epoch{ep}: valid -LL {v:.4f}")
            if v < best - 1e-4: best, bstate, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 3: break
            for g in opt.param_groups: g["lr"] *= 0.85
        net.load_state_dict(bstate); net.eval()
        if save: np.savez_compressed(f"{save['dir']}/nn_seed{sd_}.npz", **{k: t.numpy().astype(np.float32) for k, t in bstate.items()})
        Cs, Ws = [], []
        with torch.no_grad():
            for s in range(0, len(X), 4096):
                b = torch.arange(s, min(s + 4096, len(X)))
                o = net(Xt[b], Lt[b], Jt[b], Tt[b]); Cs.append(combos(o).numpy()); Ws.append(torch.softmax(o[..., 0], 1).numpy())
        allC.append(np.concatenate(Cs)); allW.append(np.concatenate(Ws))
    C = np.exp(np.mean([np.log(np.clip(c, 1e-12, 1)) for c in allC], 0)); C /= C.sum(1, keepdims=True)
    return np.mean(allW, 0), C

def gbm_win(df, feats, part, seed=1, cats=("jcd",), keep=None, rw=None):
    import lightgbm as lgb
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=seed, num_threads=os.cpu_count())
    rp = np.repeat(part, 6)
    tr, va = df[rp == 0], df[rp == 1]
    wtr = np.repeat(rw, 6)[rp == 0] if rw is not None else None
    dtr = lgb.Dataset(tr[feats], tr["win"], weight=wtr, categorical_feature=list(cats)); dva = lgb.Dataset(va[feats], va["win"], categorical_feature=list(cats), reference=dtr)
    m = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    log(f"gbm win best_iter {m.best_iteration}")
    if keep is not None: keep.append(m)
    raw = m.predict(df[feats], num_iteration=m.best_iteration).reshape(-1, 6)
    return raw / raw.sum(1, keepdims=True)

def rank_win(df, feats, part, seed=1, cats=("jcd",)):
    """並べ替えを直接学ぶ LightGBM（lambdarank）。1着3・2着2・3着1・他0。点数は検証期間で温度を合わせて確率にする"""
    import lightgbm as lgb
    params = dict(objective="lambdarank", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=seed, num_threads=os.cpu_count(),
                  label_gain=[0, 1, 3, 7], eval_at=[1, 3])
    rel = np.where(df["finish"].values == 1, 3, np.where(df["finish"].values == 2, 2, np.where(df["finish"].values == 3, 1, 0)))
    rp = np.repeat(part, 6); tr, va = rp == 0, rp == 1
    dtr = lgb.Dataset(df.loc[tr, feats], rel[tr], group=[6] * (tr.sum() // 6), categorical_feature=list(cats))
    dva = lgb.Dataset(df.loc[va, feats], rel[va], group=[6] * (va.sum() // 6), categorical_feature=list(cats), reference=dtr)
    m = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    sc = m.predict(df[feats], num_iteration=m.best_iteration).reshape(-1, 6)
    win = df["win"].values.reshape(-1, 6); vm = (part == 1) & (win.sum(1) == 1); best = None
    for t in np.arange(0.3, 3.01, 0.05):
        z = sc[vm] * t; z -= z.max(1, keepdims=True); P = np.exp(z); P /= P.sum(1, keepdims=True)
        l = np.log(np.clip((P * win[vm]).sum(1), 1e-12, 1)).mean()
        if best is None or l > best[0]: best = (l, t)
    log(f"rank win best_iter {m.best_iteration} temp {best[1]:.2f} validLL {best[0]:.4f}")
    z = sc * best[1]; z -= z.max(1, keepdims=True); P = np.exp(z); return P / P.sum(1, keepdims=True)

def save(name, Wp, C, races, part):
    m = part >= 1; Cm = C[m]; ci = races.ci.values[m]
    o = np.argsort(-Cm, 1)[:, :BM.TOPK]
    pa = np.where(ci >= 0, Cm[np.arange(len(Cm)), np.maximum(ci, 0)], np.nan)
    np.savez_compressed(f"{OUT}/preds_{name}.npz", date=races.date.dt.strftime("%Y%m%d").astype(int).values[m],
                        jcd=races.jcd.values[m].astype(np.int16), rno=races.rno.values[m].astype(np.int16),
                        W=Wp[m].astype(np.float32), top=o.astype(np.uint8), topp=np.take_along_axis(Cm, o, 1).astype(np.float32),
                        p_actual=pa.astype(np.float32), C=Cm.astype(np.float16))

def main():
    os.makedirs(OUT, exist_ok=True)
    v = os.environ.get("VARIANT", "nn")
    tag = v + os.environ.get("TAG", "")
    log(f"fold {os.environ.get('FOLD', 'main')}: train {TRAIN_FROM} valid {VALID_FROM} test {TEST_FROM}..{TEST_TO}")
    df, feats, races, y, part = load()
    log(f"variant {v}: races train {(part==0).sum()} valid {(part==1).sum()} test {(part==2).sum()}")
    rw = np.where(races.date < OLD_BEFORE, OLD_W, 1.0).astype(np.float32)
    log(f"races before {OLD_BEFORE} in train: {int(((races.date < OLD_BEFORE) & (part == 0)).sum())} weight {OLD_W}; earliest train {races.date[part == 0].min()}")
    fx = feats + (RATE + FLAGS if v not in ("nn", "base", "gbm") else [])
    if v in ("gbm_emb", "rank_emb"):                                                # 選手を覚える LightGBM：学習期間に30走以上ある選手に固有の番号（ほかは欠け）を分類の特徴として足す
        trm = np.repeat(part, 6) == 0; tv, tc = np.unique(df["toban"].values[trm], return_counts=True); keep = {t: n for n, t in enumerate(tv[tc >= 30])}
        df["tb"] = df["toban"].map(keep).astype(float); fx = fx + ["tb"]; log(f"gbm_emb: racers kept {len(keep)}")
    rep = dict(made=dt.datetime.now().isoformat(timespec="minutes"), variant=v, feats=fx, models={})
    Xf = df[fx].to_numpy(np.float32).reshape(-1, 6, len(fx))
    if v.startswith("nn"):
        num_idx = [n for n, f in enumerate(fx) if f != "jcd"]
        jcd = df["jcd"].to_numpy().reshape(-1, 6)[:, 0].astype(int)
        tb = df["toban"].to_numpy().reshape(-1, 6) if v == "nn_emb" else None
        seeds = tuple(int(x) for x in os.environ.get("NN_SEEDS", "1,2,3").split(","))
        Wn, Cn = nn_fit_predict(Xf, num_idx, jcd, y, part, toban=tb, seeds=seeds, save=dict(dir=f"{OUT}/models", fx=fx) if SAVE else None, rw=rw)
    else:
        # LightGBM 系：base（勝つ艇のモデル＋Plackett-Luce、今の本番と同じ作り）／gbm・gbm_rate（2着・3着も着順ごとのモデル）
        # 乱数を変えて学び直し、3連単の確率を対数で平均する（ニューラルネットと同じ扱い）
        seeds = tuple(int(x) for x in os.environ.get("NN_SEEDS", "1").split(","))
        ev = np.where(part >= 1)[0]; vm = part[ev] == 1; logs, Ws, abl = [], [], []
        Xc = df[CTX].to_numpy(np.float32).reshape(-1, 6, len(CTX)); cat = [fx.index(c) for c in ("jcd", "tb") if c in fx]
        for sd_ in seeds:
            km = []
            W1 = (rank_win if v.startswith("rank") else gbm_win)(df, fx, part, seed=sd_, cats=[c for c in ("jcd", "tb") if c in fx],
                                                                 **({} if v.startswith("rank") else dict(keep=km, rw=rw))); Ws.append(W1); best = None
            if v == "base":
                for a in np.arange(0.3, 1.21, 0.05):
                    for b in np.arange(0.2, 1.01, 0.1):
                        l = llc(pl(W1[ev][vm], a, b), races.ci.values[ev][vm])
                        if best is None or l > best[0]: best = (l, a, b)
                Ce = pl(W1[ev], best[1], best[2])
            else:
                m2 = BM.cond_train(Xf, Xc, y, part == 0, part == 1, 2, cat, seed=sd_, rw=rw)
                m3 = BM.cond_train(Xf, Xc, y, part == 0, part == 1, 3, cat, seed=sd_, rw=rw)
                P2, P3 = BM.cond_predict(m2, m3, Xf, Xc, ev)
                for a in np.arange(0.6, 1.41, 0.1):
                    for b in np.arange(0.6, 1.41, 0.1):
                        l = llc(BM.cond_combo(W1[ev][vm], P2[vm], P3[vm], a, b), races.ci.values[ev][vm])
                        if best is None or l > best[0]: best = (l, a, b)
                Ce = BM.cond_combo(W1[ev], P2, P3, best[1], best[2])
            if SAVE and v == "gbm_rate":                             # 本番用に保存（2026-12-04）：1着・2着・3着のモデルと a・b
                md = f"{OUT}/models"; os.makedirs(md, exist_ok=True)
                for nm_, mm in (("win", km[0]), ("m2", m2), ("m3", m3)): mm.save_model(f"{md}/gbm_seed{sd_}_{nm_}.txt", num_iteration=mm.best_iteration)
                json.dump(dict(a=float(best[1]), b=float(best[2]), fx=fx, cat=cat, ctx=CTX), open(f"{md}/gbm_seed{sd_}.json", "w"))
            abl.append([float(best[1]), float(best[2])]); logs.append(np.log(np.clip(Ce, 1e-12, 1))); log(f"seed {sd_} ab {abl[-1]}")
        Cm = np.exp(np.mean(logs, 0)); Cm /= Cm.sum(1, keepdims=True)
        Wn = np.mean(Ws, 0); Cn = np.full((len(races), 120), 1 / 120); Cn[ev] = Cm
        rep["ab"] = abl
    rep["models"][tag] = metrics(Wn, Cn, races, y, part)
    rep["fold"] = [VALID_FROM, TEST_FROM, TEST_TO]; rep["train_from"] = TRAIN_FROM; rep["old_w"] = OLD_W; rep["old_raw"] = os.environ.get("OLD_RAW", "")
    save(tag, Wn, Cn, races, part); log(tag, rep["models"][tag])
    json.dump(rep, open(f"{OUT}/report_{tag}.json", "w"), ensure_ascii=False, indent=1, default=float)
    log("done")

if __name__ == "__main__":
    main()
