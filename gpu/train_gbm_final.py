"""LightGBM part of the FROZEN model: production's gbm_rate recipe (win model + 2nd/3rd conditional models, a/b tuned),
9 seeds, train 2022-01-01..2026-10-31, early stopping and a/b on 2026-11-01..2026-12-06.
Saves lab/models/gbm_seed{s}_{win,m2,m3}.txt.gz + gbm_seed{s}.json, and the tuning-period predictions for checking the CPU predictor."""
import gzip, json, os, sys
import numpy as np
ROOT = os.environ["YOSO_ROOT"]; sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import big_model2 as B2, big_model as BM
B2.TRAIN_FROM, B2.VALID_FROM, B2.TEST_FROM, B2.TEST_TO = "2022-01-01", "2026-11-01", "2026-12-07", "2026-12-06"
MD = os.path.join(ROOT, "lab", "models"); os.makedirs(MD, exist_ok=True)
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1,2,3,4,5,6,7,8,9").split(",")]
df, feats, races, y, part = B2.load()
fx = feats + B2.RATE + B2.FLAGS
Xf = df[fx].to_numpy(np.float32).reshape(-1, 6, len(fx)); Xc = df[BM.CTX].to_numpy(np.float32).reshape(-1, 6, len(BM.CTX)); cat = [fx.index("jcd")]
ev = np.where(part >= 1)[0]; logs = []
for sd in SEEDS:
    km = []
    W1 = B2.gbm_win(df, fx, part, seed=sd, cats=["jcd"], keep=km)
    m2 = BM.cond_train(Xf, Xc, y, part == 0, part == 1, 2, cat, seed=sd)
    m3 = BM.cond_train(Xf, Xc, y, part == 0, part == 1, 3, cat, seed=sd)
    P2, P3 = BM.cond_predict(m2, m3, Xf, Xc, ev); best = None
    for a in np.arange(0.6, 1.41, 0.1):
        for b in np.arange(0.6, 1.41, 0.1):
            l = B2.llc(BM.cond_combo(W1[ev], P2, P3, a, b), races.ci.values[ev])
            if best is None or l > best[0]: best = (l, a, b)
    for nm, mm in (("win", km[0]), ("m2", m2), ("m3", m3)):
        with gzip.open(f"{MD}/gbm_seed{sd}_{nm}.txt.gz", "wt") as f: f.write(mm.model_to_string(num_iteration=mm.best_iteration))
    json.dump(dict(a=round(float(best[1]), 2), b=round(float(best[2]), 2), fx=fx, cat=cat, ctx=list(BM.CTX)), open(f"{MD}/gbm_seed{sd}.json", "w"))
    logs.append(np.log(np.clip(BM.cond_combo(W1[ev], P2, P3, best[1], best[2]), 1e-12, 1)))
    B2.log(f"seed {sd}: a {best[1]:.1f} b {best[2]:.1f} tuning-period LL {best[0]:.4f}")
L = np.mean(logs, 0); C = np.exp(L - L.max(1, keepdims=True)); C /= C.sum(1, keepdims=True)
np.savez_compressed(os.path.join(B2.W, "lab_preds", "preds_final_gbm.npz"), C=C.astype(np.float32),
                    date=races.date.dt.strftime("%Y%m%d").astype(int).values[ev], jcd=races.jcd.values[ev].astype(int), rno=races.rno.values[ev].astype(int))
B2.log("saved final gbm")
