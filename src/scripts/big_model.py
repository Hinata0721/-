"""大型更新の検証（2026-12-03、ユーザーの依頼：「モデルを変えて改変する」）。手動のワークフロー big_model.yml から動かす。

今の本番（v1.7）：LightGBM の1着確率モデル（win_model_B）→ 2着・3着は Plackett-Luce（a=0.65, b=0.4）で推定。
ここでは「別の種類のモデル」を作り、本番と同じ学習・検証・最終テストの期間で比べる。本番の予想は変えない。

  base : 本番そのまま（win_model_B ＋ Plackett-Luce）
  cond : 着順ごとのモデル。1着は本番の確率、2着は「1着の艇が分かった上で、残り5艇のどれが2着か」、
         3着は「1着・2着が分かった上で、残り4艇のどれが3着か」をそれぞれ LightGBM で学習（Plackett-Luce を使わない）
  nn   : ニューラルネット（6艇を同時に見る注意機構＝Transformer）。1着・2着・3着の並びそのものを学習（3回学習して平均）
  ens  : base・cond・nn の掛け合わせ（重みは検証期間だけで決める）

期間（本番と同じ。広げない）：学習 2022-01〜2025-06、検証 2025-07〜12、最終テスト 2026-01〜11。予想の記録は使わない。
出力：work/model_big/report.json（当てはまりなど）と preds_<名前>.npz（レースごとの1着確率・上位20点と確率・実際の組の確率）。
レース選び・金額配分・回収率の比較は、この出力を使って本番と同じ手順で行う。
"""
import datetime as dt, itertools, json, os, subprocess, sys, time
import numpy as np, pandas as pd

ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
W = os.path.join(ROOT, "work"); OUT = os.path.join(W, "model_big")
TRAIN_FROM, VALID_FROM, TEST_FROM, TEST_TO = "2022-01-01", "2025-07-01", "2026-01-01", "2026-11-30"
PERMS = np.array(list(itertools.permutations(range(6), 3)))
LUT = {tuple(p): n for n, p in enumerate(PERMS)}
CTX = ["lane", "cls_n", "nat_win", "nat_2", "loc_win", "motor_2", "boat_2", "ex_time", "ex_rank", "rc_win", "rc_top2",
       "rc_top3", "avg_st", "rc_st", "ser_pts", "f_rate", "weight"]
TOPK = 20
T0 = time.time()

def log(*a): print(f"{time.time() - T0:7.0f}s", *a, flush=True)

def load():
    import features as F
    feats = list(F.FEATS_V3)
    if not os.path.exists(f"{W}/features.parquet") or os.environ.get("REBUILD") == "1":
        log("features"); subprocess.run([sys.executable, f"{ROOT}/src/scripts/features.py"], check=True, stdout=subprocess.DEVNULL)
    df = pd.read_parquet(f"{W}/features.parquet")
    key = ["date", "jcd", "rno"]
    df = df[(df.date >= TRAIN_FROM) & (df.date <= TEST_TO)]
    ok = (df.groupby(key)["lane"].transform("size") == 6) & (df.groupby(key)["ex_time"].transform("count") == 6)
    df = df[ok].sort_values(key + ["lane"]).reset_index(drop=True)
    df["win"] = (df["finish"] == 1).astype(int)
    races = df.iloc[::6][key + ["tri"]].reset_index(drop=True)
    y = np.full((len(races), 3), -1)
    for n, t in enumerate(races["tri"]):
        if isinstance(t, str) and t.count("-") == 2:
            a = [int(x) - 1 for x in t.split("-")]
            if len(set(a)) == 3 and all(0 <= x < 6 for x in a): y[n] = a
    races["ci"] = [LUT.get(tuple(r), -1) if r[0] >= 0 else -1 for r in y]
    part = np.where(races.date < VALID_FROM, 0, np.where(races.date < TEST_FROM, 1, 2))
    return df, feats, races, y, part

# ---------------- base（本番） ----------------
def base_win(df, feats):
    import lightgbm as lgb
    cfg = json.load(open(f"{W}/engine_config.json"))
    m = lgb.Booster(model_file=f"{W}/{cfg['model_file']}")
    raw = m.predict(df[feats], num_iteration=m.best_iteration or None).reshape(-1, 6)
    return raw / raw.sum(1, keepdims=True), (cfg["a"], cfg["b"])

def pl(P, a, b):
    Pa, Pb = P ** a, P ** b; i, j, k = PERMS.T
    C = P[:, i] * Pa[:, j] / (Pa.sum(1, keepdims=True) - Pa[:, i]) * Pb[:, k] / (Pb.sum(1, keepdims=True) - Pb[:, i] - Pb[:, j])
    return C / C.sum(1, keepdims=True)

# ---------------- cond（着順ごとの LightGBM） ----------------
def cond_rows(Xf, Xc, r, first, cand, second=None):
    """Xf: (R,6,F) 全特徴, Xc: (R,6,K) 文脈。r/first/cand/second は同じ長さの配列。1行＝候補の艇1つ"""
    lc, lf = Xc[r, cand, 0], Xc[r, first, 0]
    parts = [Xf[r, cand], Xc[r, first], Xc[r, cand, 1:] - Xc[r, first, 1:], (lc - lf)[:, None], (lc < lf)[:, None].astype(np.float32)]
    if second is not None:
        ls = Xc[r, second, 0]
        parts += [Xc[r, second], Xc[r, cand, 1:] - Xc[r, second, 1:], (lc - ls)[:, None], (lc < ls)[:, None].astype(np.float32)]
    return np.concatenate(parts, 1).astype(np.float32)

def cond_train(Xf, Xc, y, tr, va, stage, cat_idx, seed=1, rw=None):
    import lightgbm as lgb
    def build(mask):
        R = np.where(mask & (y[:, 0] >= 0))[0]
        rows, lab, grp, wt = [], [], [], []
        for c in range(6):
            sel = R[(y[R, 0] != c) & ((y[R, 1] != c) if stage == 3 else True)]
            wt.append(rw[sel] if rw is not None else np.ones(len(sel)))
            if stage == 2:
                rows.append(cond_rows(Xf, Xc, sel, y[sel, 0], np.full(len(sel), c))); lab.append(y[sel, 1] == c)
            else:
                rows.append(cond_rows(Xf, Xc, sel, y[sel, 0], np.full(len(sel), c), y[sel, 1])); lab.append(y[sel, 2] == c)
        return np.concatenate(rows), np.concatenate(lab).astype(int), np.concatenate(wt)
    Xt, yt, wtr = build(tr); Xv, yv, _ = build(va)
    log(f"cond stage{stage}: train rows {len(Xt)} valid rows {len(Xv)}")
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=seed, num_threads=os.cpu_count())
    dtr = lgb.Dataset(Xt, yt, weight=wtr, categorical_feature=cat_idx); dva = lgb.Dataset(Xv, yv, categorical_feature=cat_idx, reference=dtr)
    m = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    log(f"cond stage{stage}: best_iter {m.best_iteration}")
    return m

def cond_predict(m2, m3, Xf, Xc, idx, chunk=4000):
    """返り値 P2 (n,6,6): P2[r,i,j]=1着iのとき2着jの確率（正規化前の素点）, P3 (n,120)：組ごとの3着の素点"""
    P2 = np.zeros((len(idx), 6, 6), np.float32); P3 = np.zeros((len(idx), 120), np.float32)
    pairs = [(i, j) for i in range(6) for j in range(6) if i != j]
    for s in range(0, len(idx), chunk):
        r0 = idx[s:s + chunk]; n = len(r0)
        rr = np.repeat(r0, 30); fi = np.tile([p[0] for p in pairs], n); cj = np.tile([p[1] for p in pairs], n)
        p = m2.predict(cond_rows(Xf, Xc, rr, fi, cj), num_iteration=m2.best_iteration).reshape(n, 30)
        for q, (i, j) in enumerate(pairs): P2[s:s + n, i, j] = p[:, q]
        rr = np.repeat(r0, 120); a, b, c = (np.tile(PERMS[:, t], n) for t in range(3))
        P3[s:s + n] = m3.predict(cond_rows(Xf, Xc, rr, a, c, b), num_iteration=m3.best_iteration).reshape(n, 120)
    return P2, P3

def cond_combo(Wp, P2, P3, a=1.0, b=1.0):
    i, j, k = PERMS.T
    L2 = np.log(np.clip(P2, 1e-6, 1)) * a
    L2 = np.where(np.eye(6, dtype=bool)[None], -np.inf, L2)
    L2 = L2 - np.log(np.exp(L2 - L2.max(2, keepdims=True)).sum(2, keepdims=True)) - L2.max(2, keepdims=True)
    L3 = np.log(np.clip(P3, 1e-6, 1)) * b                       # 組ごと → (i,j) ごとに4つで正規化
    key = i * 6 + j
    L3n = np.empty_like(L3)
    for kv in np.unique(key):
        cols = np.where(key == kv)[0]
        x = L3[:, cols]; mx = x.max(1, keepdims=True)
        L3n[:, cols] = x - mx - np.log(np.exp(x - mx).sum(1, keepdims=True))
    C = np.exp(np.log(np.clip(Wp[:, i], 1e-9, 1)) + L2[:, i, j] + L3n)
    return C / C.sum(1, keepdims=True)

# ---------------- nn（Transformer） ----------------
def nn_fit_predict(Xf, num_idx, jcd, y, part, seeds=None):
    seeds = seeds or tuple(int(x) for x in os.environ.get("NN_SEEDS", "1,2,3").split(","))
    D, NL = int(os.environ.get("NN_D", "64")), int(os.environ.get("NN_LAYERS", "3"))
    import torch, torch.nn as nn
    torch.set_num_threads(os.cpu_count())
    X = Xf[:, :, num_idx].astype(np.float32)
    trm = part == 0
    mu = np.nanmean(X[trm].reshape(-1, X.shape[2]), 0); sd = np.nanstd(X[trm].reshape(-1, X.shape[2]), 0) + 1e-6
    miss = np.isnan(X).astype(np.float32)
    X = np.nan_to_num((X - mu) / sd, nan=0.0).clip(-6, 6)
    X = np.concatenate([X, miss[:, :, miss[trm].reshape(-1, X.shape[2]).mean(0) > 0.001]], 2).astype(np.float32)
    lane = np.tile(np.arange(6), (len(X), 1))
    Xt = torch.tensor(X); Jt = torch.tensor(jcd.astype(np.int64)); Lt = torch.tensor(lane); Yt = torch.tensor(np.maximum(y, 0))

    class Net(nn.Module):
        def __init__(s, f, d=D):
            super().__init__()
            s.inp = nn.Sequential(nn.Linear(f, d), nn.GELU(), nn.Linear(d, d))
            s.lane = nn.Embedding(6, d); s.ven = nn.Embedding(25, d)
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, activation="gelu"), NL)
            s.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        def forward(s, x, l, j):
            h = s.inp(x) + s.lane(l) + s.ven(j)[:, None, :]
            return s.head(s.enc(h))                                      # (B,6,3)：1着・2着・3着の強さ

    def nll(o, yy):
        b = torch.arange(len(yy))
        s1, s2, s3 = o[..., 0], o[..., 1], o[..., 2]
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
        L2 = torch.log_softmax(e2, 2)                                   # (B,i,j)
        e3 = s3[:, None, None, :].expand(-1, 6, 6, -1).clone()
        ar = torch.arange(6)
        e3[:, ar, :, ar] = -1e9; e3[:, :, ar, ar] = -1e9
        L3 = torch.log_softmax(e3, 3)
        return torch.exp(L1[:, i] + L2[:, i, j] + L3[:, i, j, k])

    lab = (y[:, 0] >= 0)
    tri = np.where((part == 0) & lab)[0]; vai = np.where((part == 1) & lab)[0]
    allC = []; allW = []
    for sd_ in seeds:
        torch.manual_seed(sd_); rng = np.random.default_rng(sd_)
        net = Net(X.shape[2]); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
        best, bstate, bad = 1e9, None, 0
        for ep in range(30):
            net.train(); perm = rng.permutation(tri)
            for s in range(0, len(perm), 512):
                b = torch.tensor(perm[s:s + 512])
                loss = nll(net(Xt[b], Lt[b], Jt[b]), Yt[b]).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            net.eval()
            with torch.no_grad():
                v = sum(nll(net(Xt[b], Lt[b], Jt[b]), Yt[b]).sum().item()
                        for b in (torch.tensor(vai[s:s + 4096]) for s in range(0, len(vai), 4096))) / len(vai)
            log(f"nn seed{sd_} epoch{ep}: valid -LL {v:.4f}")
            if v < best - 1e-4: best, bstate, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 3: break
            for g in opt.param_groups: g["lr"] *= 0.85
        net.load_state_dict(bstate); net.eval()
        Cs, Ws = [], []
        with torch.no_grad():
            for s in range(0, len(X), 4096):
                b = torch.arange(s, min(s + 4096, len(X)))
                o = net(Xt[b], Lt[b], Jt[b]); Cs.append(combos(o).numpy()); Ws.append(torch.softmax(o[..., 0], 1).numpy())
        allC.append(np.concatenate(Cs)); allW.append(np.concatenate(Ws))
    C = np.exp(np.mean([np.log(np.clip(c, 1e-12, 1)) for c in allC], 0)); C /= C.sum(1, keepdims=True)
    Wn = np.mean(allW, 0)
    return Wn, C

# ---------------- 評価・保存 ----------------
def llc(C, ci): ok = ci >= 0; return float(np.log(np.clip(C[ok, ci[ok]], 1e-12, 1)).mean())
def llw(Wp, y): ok = y[:, 0] >= 0; return float(np.log(np.clip(Wp[ok, y[ok, 0]], 1e-12, 1)).mean())

def metrics(Wp, C, races, y, part):
    out = {}
    for p, nm in ((1, "valid"), (2, "test")):
        m = part == p; ci = races.ci.values[m]
        o = np.argsort(-C[m], 1)[:, :12]; hit = (o == ci[:, None]).any(1) & (ci >= 0)
        conf = np.take_along_axis(C[m], o, 1).sum(1)
        res = dict(win_ll=llw(Wp[m], y[m]), tri_ll=llc(C[m], ci), top12_hit=float(hit[ci >= 0].mean()), top12_conf=float(conf[ci >= 0].mean()))
        for q in (0.05, 0.10, 0.15):                                   # 自信度の上位q のレースだけ選んだときの的中率
            th = np.quantile(conf, 1 - q); s = (conf >= th) & (ci >= 0); res[f"hit_top{int(q*100)}pct"] = float(hit[s].mean())
        out[nm] = res
    return out

def save(name, Wp, C, races, part):
    m = part >= 1; Cm = C[m]
    o = np.argsort(-Cm, 1)[:, :TOPK]
    ci = races.ci.values[m]
    pa = np.where(ci >= 0, Cm[np.arange(len(Cm)), np.maximum(ci, 0)], np.nan)
    np.savez_compressed(f"{OUT}/preds_{name}.npz", date=races.date.dt.strftime("%Y%m%d").astype(int).values[m],
                        jcd=races.jcd.values[m].astype(np.int16), rno=races.rno.values[m].astype(np.int16),
                        W=Wp[m].astype(np.float32), top=o.astype(np.uint8), topp=np.take_along_axis(Cm, o, 1).astype(np.float32),
                        p_actual=pa.astype(np.float32))

def main():
    os.makedirs(OUT, exist_ok=True)
    only = set(os.environ.get("ONLY", "base,cond,nn,ens").split(","))
    df, feats, races, y, part = load()
    log(f"races: train {(part==0).sum()} valid {(part==1).sum()} test {(part==2).sum()}")
    rep = dict(made=dt.datetime.now().isoformat(timespec="minutes"), periods=dict(train=[TRAIN_FROM, VALID_FROM], valid=[VALID_FROM, TEST_FROM],
               test=[TEST_FROM, TEST_TO]), races=dict(train=int((part == 0).sum()), valid=int((part == 1).sum()), test=int((part == 2).sum())), models={})
    Wb, (a0, b0) = base_win(df, feats)
    Cb = pl(Wb, a0, b0)
    rep["models"]["base"] = dict(desc="本番（win_model_B＋Plackett-Luce）", **metrics(Wb, Cb, races, y, part)); save("base", Wb, Cb, races, part)
    log("base", rep["models"]["base"])
    json.dump(rep, open(f"{OUT}/report.json", "w"), ensure_ascii=False, indent=1)
    Xf = df[feats].to_numpy(np.float32).reshape(-1, 6, len(feats))
    Xc = df[CTX].to_numpy(np.float32).reshape(-1, 6, len(CTX))
    Cc = Cn = None
    if "nn" in only:
        num_idx = [n for n, f in enumerate(feats) if f != "jcd"]
        jcd = df["jcd"].to_numpy().reshape(-1, 6)[:, 0].astype(int)
        Wn, Cn = nn_fit_predict(Xf, num_idx, jcd, y, part)
        rep["models"]["nn" + os.environ.get("NN_TAG", "")] = dict(desc="ニューラルネット（Transformer・6艇を同時に見て1〜3着の並びを学習・3回平均）", **metrics(Wn, Cn, races, y, part))
        save("nn" + os.environ.get("NN_TAG", ""), Wn, Cn, races, part); log("nn", rep["models"]["nn" + os.environ.get("NN_TAG", "")])
        json.dump(rep, open(f"{OUT}/report.json", "w"), ensure_ascii=False, indent=1)
    if "cond" in only:
        cat = [feats.index("jcd")]
        m2 = cond_train(Xf, Xc, y, part == 0, part == 1, 2, cat)
        m3 = cond_train(Xf, Xc, y, part == 0, part == 1, 3, cat)
        ev = np.where(part >= 1)[0]
        P2, P3 = cond_predict(m2, m3, Xf, Xc, ev)
        log("cond predicted")
        vm = (part[ev] == 1)
        best = None
        for a in np.arange(0.6, 1.41, 0.1):
            for b in np.arange(0.6, 1.41, 0.1):
                C = cond_combo(Wb[ev][vm], P2[vm], P3[vm], a, b); l = llc(C, races.ci.values[ev][vm])
                if best is None or l > best[0]: best = (l, a, b)
        Cc = np.zeros((len(races), 120), np.float32); Cc[ev] = cond_combo(Wb[ev], P2, P3, best[1], best[2])
        Cc[part == 0] = 1 / 120
        rep["models"]["cond"] = dict(desc="着順ごとのモデル（1着は本番、2着・3着は条件付きLightGBM）", a=best[1], b=best[2], **metrics(Wb, Cc, races, y, part))
        save("cond", Wb, Cc, races, part); log("cond", rep["models"]["cond"])
        json.dump(rep, open(f"{OUT}/report.json", "w"), ensure_ascii=False, indent=1)
        del P2, P3
    if "ens" in only and Cc is not None and Cn is not None:
        vm = part == 1; ci = races.ci.values
        Lb, Lc, Ln = (np.log(np.clip(x, 1e-12, 1)) for x in (Cb, Cc, Cn))
        best = None
        for wb in np.arange(0, 1.01, 0.1):
            for wc in np.arange(0, 1.01 - wb, 0.1):
                wn = 1 - wb - wc
                L = wb * Lb[vm] + wc * Lc[vm] + wn * Ln[vm]; C = np.exp(L - L.max(1, keepdims=True)); C /= C.sum(1, keepdims=True)
                l = llc(C, ci[vm])
                if best is None or l > best[0]: best = (l, wb, wc, wn)
        L = best[1] * Lb + best[2] * Lc + best[3] * Ln; Ce = np.exp(L - L.max(1, keepdims=True)); Ce /= Ce.sum(1, keepdims=True)
        bw = None
        for w in np.arange(0, 1.01, 0.1):
            Wm = w * Wb + (1 - w) * Wn; l = llw(Wm[vm], y[vm])
            if bw is None or l > bw[0]: bw = (l, w)
        We = bw[1] * Wb + (1 - bw[1]) * Wn
        rep["models"]["ens"] = dict(desc="base・cond・nn の掛け合わせ（重みは検証期間で決定）", w_base=best[1], w_cond=best[2], w_nn=best[3], w_win_base=bw[1],
                                    **metrics(We, Ce, races, y, part))
        save("ens", We, Ce, races, part); log("ens", rep["models"]["ens"])
    json.dump(rep, open(f"{OUT}/report.json", "w"), ensure_ascii=False, indent=1)
    log("done")

if __name__ == "__main__":
    main()
