"""Production's gbm_rate LightGBM (same recipe as the production mix, 9 seeds) with the 直前情報 inputs from gpu/prep_pv.py.
Train 2022-01..2025-06, valid 2025-07..12 (early stopping, a/b), predicts valid+test. Saves work/lab_preds/preds_gbm_pv.npz."""
import os, sys
import numpy as np, pandas as pd
ROOT = os.environ["YOSO_ROOT"]; sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import big_model2 as B2, big_model as BM
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1,2,3,4,5,6,7,8,9").split(",")]
df, feats, races, y, part = B2.load()
pf = pd.read_parquet(os.path.join(B2.W, "lab_pv_feats.parquet"))
df = df.drop(columns=["wind", "wave"]).merge(pf, on=["date", "jcd", "rno", "lane"], how="left").sort_values(["date", "jcd", "rno", "lane"]).reset_index(drop=True)
z = np.load(os.path.join(B2.W, "lab_data_pv.npz")); fx = [str(f) for f in z["fx"]]
assert (df["toban"].to_numpy().reshape(-1, 6) == z["toban"]).all()
Xf = df[fx].to_numpy(np.float32).reshape(-1, 6, len(fx)); Xc = df[BM.CTX].to_numpy(np.float32).reshape(-1, 6, len(BM.CTX)); cat = [fx.index("jcd")]
ev = np.where(part >= 1)[0]; vm = part[ev] == 1; logs = []
for sd in SEEDS:
    W1 = B2.gbm_win(df, fx, part, seed=sd, cats=["jcd"])
    m2 = BM.cond_train(Xf, Xc, y, part == 0, part == 1, 2, cat, seed=sd); m3 = BM.cond_train(Xf, Xc, y, part == 0, part == 1, 3, cat, seed=sd)
    P2, P3 = BM.cond_predict(m2, m3, Xf, Xc, ev); best = None
    for a in np.arange(0.6, 1.41, 0.1):
        for b in np.arange(0.6, 1.41, 0.1):
            l = B2.llc(BM.cond_combo(W1[ev][vm], P2[vm], P3[vm], a, b), races.ci.values[ev][vm])
            if best is None or l > best[0]: best = (l, a, b)
    logs.append(np.log(np.clip(BM.cond_combo(W1[ev], P2, P3, best[1], best[2]), 1e-12, 1))); B2.log(f"seed {sd}: valid LL {best[0]:.4f}")
L = np.mean(logs, 0); C = np.exp(L - L.max(1, keepdims=True)); C /= C.sum(1, keepdims=True)
np.savez_compressed(os.path.join(B2.W, "lab_preds", "preds_gbm_pv.npz"), C=C.astype(np.float32), date=z["date"][ev], jcd=z["jcd_r"][ev], rno=z["rno"][ev])
B2.log("saved gbm_pv")
