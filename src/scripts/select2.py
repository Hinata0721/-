import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""⑤ レース選びの二段目（ライブ並行記録のみ。表示・買い目・見送りには使わない）。2026-12-02 に固定。
自信度（12点の確率の合計）だけでなく、確率の形（上位6点の合計・1番目の買い目の確率・1着確率の上位3艇・ばらつき）と、
2着・3着を枠の並びで補正した12点の合計から「12点が当たる見込み」を出し、基準以上なら「予想する」とする。
係数・基準は検証期間（2025-07〜12）だけで決めたもの（`select2_fit.py` が `work/select2.json` を作る）。
買い目は現行と同じ確率上位12点。風速4m以下・データ不足なしは現行と同じ条件。"""
import json, math, os
import numpy as np
from itertools import permutations
PERMS = np.array(list(permutations(range(6), 3)))
_E = np.eye(6, dtype=bool)
FEATS = ["lcb", "lcn", "c6", "t1", "w1", "w2", "w3", "ent"]

def _lsm(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True); return x - m - np.log(np.exp(x - m).sum(axis=axis, keepdims=True))

def cond_probs(W, p):
    """2着・3着を枠の並びで補正した120通りの確率。W: (N,6) 1着確率。p: select2.json の cond。"""
    LW = np.log(np.clip(W / W.sum(1, keepdims=True), 1e-6, 1))
    s1 = p["g"] * LW + np.array(p["c"])[None]
    s2 = p["a2"] * LW[:, None, :] + np.array(p["T2"])[None]; s2 = np.where(_E[None], -np.inf, s2)
    s3 = p["a3"] * LW[:, None, None, :] + np.array(p["T3a"])[None, :, None, :] + np.array(p["T3b"])[None, None, :, :]
    s3 = np.where((_E[:, None, :] | _E[None, :, :])[None], -np.inf, s3)
    l1, l2, l3 = _lsm(s1), _lsm(s2), _lsm(s3)
    i, j, k = PERMS[:, 0], PERMS[:, 1], PERMS[:, 2]
    return np.exp(l1[:, i] + l2[:, i, j] + l3[:, i, j, k])

def features(W, C, Cn):
    """W: (N,6) 1着確率, C: (N,120) 現行の3連単確率, Cn: (N,120) 補正後。返り値 (N,8)"""
    W = W / W.sum(1, keepdims=True)
    sb = -np.sort(-C, 1); sn = -np.sort(-Cn, 1); sw = -np.sort(-W, 1)
    cb = np.clip(sb[:, :12].sum(1), 1e-6, 1 - 1e-6); cn = np.clip(sn[:, :12].sum(1), 1e-6, 1 - 1e-6)
    return np.stack([np.log(cb / (1 - cb)), np.log(cn / (1 - cn)), sb[:, :6].sum(1), sb[:, 0],
                     sw[:, 0], sw[:, 1], sw[:, 2], -(W * np.log(W + 1e-9)).sum(1)], 1)

def score(W, C, cfg):
    W = np.atleast_2d(np.asarray(W, float)); C = np.atleast_2d(np.asarray(C, float))
    X = (features(W, C, cond_probs(W, cfg["cond"])) - np.array(cfg["mu"])) / np.array(cfg["sd"])
    return X @ np.array(cfg["coef"][1:]) + cfg["coef"][0]

def load(root=ROOT):
    fn = os.path.join(root, "work", "select2.json")
    return json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else None
