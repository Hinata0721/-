"""期間をずらした学習で「学習に使っていない期間の120通りの確率」を作る（2025年まで）。
各期間：その期間の前日までのデータで学習（回数は固定）→ その半年を予想。
使い方：python c13_oof.py 2023-07-01 2024-01-01 2024-07-01 2025-01-01 2025-07-01
出力：$C13_DATA/oof/P_<開始日>.npy と keys_<開始日>.parquet"""
import os, sys, time, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c13_model import load, feat_cols, tensor, Chain

D = os.environ["C13_DATA"]
CFG = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "c13_train.json")))


def run(start):
    s = pd.Timestamp(start); e = s + pd.DateOffset(months=6)
    X, R = load()
    cols = feat_cols(X); F = tensor(X, cols)
    tr = ((R.date < s) & R.ok).to_numpy()
    te = ((R.date >= s) & (R.date < e)).to_numpy()
    Ps = []
    for seed in CFG["seeds"]:
        ch = Chain(cols)
        ch.fit(F[tr], R[tr], rounds=tuple(CFG["rounds"]), params=CFG["params"], seed=seed, log=lambda m: print(start, seed, m, flush=True))
        Ps.append(ch.predict(F[te]))
    P = np.mean(Ps, 0)
    os.makedirs(f"{D}/oof", exist_ok=True)
    np.save(f"{D}/oof/P_{start}.npy", P.astype(np.float32))
    R[te].reset_index(drop=True).to_parquet(f"{D}/oof/keys_{start}.parquet")


if __name__ == "__main__":
    for st in sys.argv[1:]:
        t = time.time(); run(st); print(st, "done", round(time.time() - t), flush=True)
