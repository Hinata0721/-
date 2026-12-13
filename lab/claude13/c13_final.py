"""最終モデル：2025-12-31 までのデータだけで学習して保存する（学習回数・設定は c13_train.json で固定）。
2026年の結果はここでは一切読まない（学習に使う行は date < 2026-01-01 だけ）。
出力：$C13_DATA/final/chain_seed*.pkl"""
import os, sys, json, pickle, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c13_model import load, feat_cols, tensor, Chain

D = os.environ["C13_DATA"]
HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(f"{HERE}/c13_train.json"))
END = pd.Timestamp("2026-01-01")

if __name__ == "__main__":
    X, R = load()
    cols = feat_cols(X); F = tensor(X, cols)
    tr = ((R.date < END) & R.ok).to_numpy()
    assert R.date[tr].max() < END
    os.makedirs(f"{D}/final", exist_ok=True)
    for seed in CFG["seeds"]:
        t = time.time()
        ch = Chain(cols)
        ch.fit(F[tr], R[tr], rounds=tuple(CFG["rounds_final"]), params=CFG["params"], seed=seed,
               log=lambda m: print("final", seed, m, flush=True))
        pickle.dump(ch, open(f"{D}/final/chain_seed{seed}.pkl", "wb"))
        print("seed", seed, "saved", round(time.time() - t), flush=True)
