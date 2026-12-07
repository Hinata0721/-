"""Production's gbm_rate LightGBM (win model + 2nd/3rd-place models, a/b tuned on validation) with race-history summary
features added. History = the racer's last 10 / 30 starts from days strictly before the race day (work/lab_hist.npz).
Env: SEEDS (default 1), TAG. Saves work/lab_preds/preds_<TAG>.npz like the other runs."""
import os, sys, time
import numpy as np, pandas as pd
ROOT = os.environ["YOSO_ROOT"]
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import big_model2 as B2, big_model as BM

TAG = os.environ.get("TAG", "gbm_hist"); SEEDS = [int(s) for s in os.environ.get("SEEDS", "1").split(",")]
df, feats, races, y, part = B2.load()
zh = np.load(os.path.join(B2.W, "lab_hist.npz")); z = np.load(os.path.join(B2.W, "lab_data.npz"))
assert (df["toban"].to_numpy().reshape(-1, 6) == z["toban"]).all()          # same row order as the history indices
S = zh["S"].astype(np.float32); hidx = zh["hidx"]; sday = zh["sday"]
tday = ((pd.to_datetime(z["date"].astype(str)) - pd.Timestamp("2000-01-01")).days).values
new = {}
for n in (10, 30):
    ix = hidx[:, :, -n:]; ok = ix >= 0; cnt = ok.sum(2); X = S[np.maximum(ix, 0)] * ok[..., None]
    den = np.maximum(cnt, 1)[..., None]; M = X.sum(2) / den                  # mean of each per-start feature
    finpos = (M[..., :6] * np.arange(1, 7)).sum(-1) / np.maximum(M[..., :6].sum(-1), 1e-6)
    new.update({f"h{n}_win": M[..., 0], f"h{n}_top2": M[..., 0] + M[..., 1], f"h{n}_top3": M[..., :3].sum(-1),
                f"h{n}_fin": np.where(cnt > 0, finpos, np.nan), f"h{n}_f": M[..., 6], f"h{n}_bad": M[..., 7] + M[..., 8],
                f"h{n}_st": np.where(cnt > 0, M[..., 22] * 0.07 + 0.16, np.nan), f"h{n}_cchg": M[..., 21],
                f"h{n}_exr": np.where(cnt > 0, M[..., 25], np.nan), f"h{n}_n": cnt.astype(np.float32)})
last = hidx[:, :, -1]
new["h_days"] = np.where(last >= 0, tday[:, None] - sday[np.maximum(last, 0)], np.nan).astype(np.float32)
hf = list(new)
for c in hf: df[c] = new[c].reshape(-1)
g = df.groupby(["date", "jcd", "rno"])
for c in ("h10_win", "h30_win", "h10_fin", "h30_top3", "h10_st"):           # in-race comparisons, like production's *_dev features
    df[c + "_dev"] = df[c] - g[c].transform("mean"); hf.append(c + "_dev")
fx = feats + B2.RATE + B2.FLAGS + hf
B2.log(f"{TAG}: {len(fx)} features ({len(hf)} history)")
ev = np.where(part >= 1)[0]; vm = part[ev] == 1; logs = []
Xf = df[fx].to_numpy(np.float32).reshape(-1, 6, len(fx)); Xc = df[BM.CTX].to_numpy(np.float32).reshape(-1, 6, len(BM.CTX))
cat = [fx.index("jcd")]
for sd in SEEDS:
    W1 = B2.gbm_win(df, fx, part, seed=sd, cats=["jcd"])
    m2 = BM.cond_train(Xf, Xc, y, part == 0, part == 1, 2, cat, seed=sd)
    m3 = BM.cond_train(Xf, Xc, y, part == 0, part == 1, 3, cat, seed=sd)
    P2, P3 = BM.cond_predict(m2, m3, Xf, Xc, ev); best = None
    for a in np.arange(0.6, 1.41, 0.1):
        for b in np.arange(0.6, 1.41, 0.1):
            l = B2.llc(BM.cond_combo(W1[ev][vm], P2[vm], P3[vm], a, b), races.ci.values[ev][vm])
            if best is None or l > best[0]: best = (l, a, b)
    logs.append(np.log(np.clip(BM.cond_combo(W1[ev], P2, P3, best[1], best[2]), 1e-12, 1)))
    B2.log(f"seed {sd}: a {best[1]:.1f} b {best[2]:.1f} valid LL {best[0]:.4f}")
L = np.mean(logs, 0); C = np.exp(L - L.max(1, keepdims=True)); C /= C.sum(1, keepdims=True)
os.makedirs(os.path.join(B2.W, "lab_preds"), exist_ok=True)
np.savez_compressed(os.path.join(B2.W, "lab_preds", f"preds_{TAG}.npz"), C=C.astype(np.float32), date=z["date"][ev], jcd=z["jcd_r"][ev], rno=z["rno"][ev])
B2.log("saved", TAG)
