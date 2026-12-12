"""穴専用の3連単15点の並行記録（2026-12-11〜。表示は持ち主だけ・お金はかけない・本番の13点と判定には使わない）
ユーザーの依頼（2026-12-11）：「穴専用に作れないのもう一つの新しいモデル」「15点でラウンドは7で的中率40」「100、200とかそういうまんけんもいるよそこ大事だよ」「一番最適解を作ってよ」。
- 本番と同じ混ぜた形の確率（C：3連単120通り・P：1着確率）から、「その目が当たったら払戻が10倍以上か／100倍以上か」の見込み（ロジスティック回帰 g）を出す
- 2026-12-12 からの形（ユーザーが「50倍狙いに切り替え」を選んだ）：50倍狙い10点（確率×g50 の上位）＋万舟狙い5点（確率×g100 の上位、重なりは除く）＝15点、各100円
  レースの点数＝50倍狙い10点の 確率×g50 の合計＋3×万舟狙い5点の 確率×g100 の合計。基準以上のレース（1日約7R）
  2026年1〜11月で1回だけ採点：1日6.6R・50倍以上の的中12.8%（30倍以上15.5%・全体15.9%）・100倍以上92本・200倍以上6本・回収89.3%
- それまでの形（work/ana15_model_x10.json）：10倍狙い10点（確率×g10 の上位）＋万舟狙い5点＝15点、各100円
- レースの点数＝10倍狙い10点の 確率×g10 の合計＋10×万舟狙い5点の 確率×g100 の合計。基準 thr 以上のレースだけ買ったことにする（1日約7R）
- 係数と基準は2024年7月〜2025年12月の予想（学習に使っていない期間）だけで決め、2026年1〜11月で1回だけ採点：
  1日7.0R・10倍以上の的中47.0%（全体の的中53.9%）・100倍以上の的中32本・200倍以上9本・回収76.6%（各100円）
モデルは work/ana15_model.json（numpy だけで計算）"""
import json, os, itertools
import numpy as np
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
P3 = np.array(list(itertools.permutations(range(6), 3)))
_M = None


def load():
    global _M
    if _M is None:
        _M = json.load(open(os.path.join(ROOT, "work", "ana15_model.json"), encoding="utf-8"))
        _M.setdefault("form", "x10"); _M.setdefault("g_lo", "g1000"); _M.setdefault("g_hi", "g10000")
        for k in (_M["g_lo"], _M["g_hi"]):
            _M[k] = {a: np.asarray(v, float) for a, v in _M[k].items()}
    return _M


def feats(C, W):
    """C (n,120)・W (n,6) → 特徴 (n,120,k)。順番は ana15_model.json の names と同じ"""
    C = np.clip(np.asarray(C, float), 1e-7, 1); W = np.clip(np.asarray(W, float), 1e-6, 1); n = len(C)
    lp = np.log(C)
    rank = np.argsort(np.argsort(-C, 1), 1) + 1
    H = -(C * lp).sum(1); P1 = W[:, 0]
    srt = -np.sort(-C, 1); top1 = srt[:, 0]; c13 = srt[:, :13].sum(1)
    F = []
    def add(x): F.append(np.broadcast_to(x, (n, 120)).astype(np.float32))
    add(lp); add(lp ** 2 / 10); add(np.log(rank))
    add(H[:, None]); add(P1[:, None]); add(c13[:, None]); add(np.log(top1)[:, None])
    add(lp * H[:, None]); add(lp * P1[:, None]); add(lp * c13[:, None])
    for pos in range(3):
        for lane in range(1, 6):
            add((P3[:, pos] == lane)[None, :].astype(float))
    add(np.log(W[:, P3[:, 0]])); add(np.log(W[:, P3[:, 1]])); add(np.log(W[:, P3[:, 2]]))
    h1 = (P3[:, 0] == 0)[None, :].astype(float)
    add(h1 * P1[:, None]); add(h1 * H[:, None])
    return np.stack(F, 2)


def _g(m, F):
    Z = (F - m["mu"]) / m["sd"]
    return 1 / (1 + np.exp(-(m["b"][0] + Z @ m["b"][1:])))


def pick(C, W):
    """C (n,120)・W (n,6) → 買い目の番号 (n,15：10倍狙い10点・万舟狙い5点の順)、レースの点数 (n,)"""
    M = load(); C = np.asarray(C, float); C = C / C.sum(1, keepdims=True); W = np.asarray(W, float); W = W / W.sum(1, keepdims=True)
    F = feats(C, W); B, N, lam = int(M["B"]), int(M["N"]), float(M["lam"])
    S1 = (C * _g(M[M["g_lo"]], F)).astype(np.float32); S2 = (C * _g(M[M["g_hi"]], F)).astype(np.float32)
    i2 = np.argsort(-S2, 1)[:, :B]; S1m = S1.copy(); np.put_along_axis(S1m, i2, -1, 1)
    i1 = np.argsort(-S1m, 1)[:, :N - B]
    rs = np.take_along_axis(S1, i1, 1).sum(1) + lam * np.take_along_axis(S2, i2, 1).sum(1)
    return np.concatenate([i1, i2], 1), rs


def record(C, P, PERMS):
    """1レース分の記録。PERMS は predict.py の並び（itertools.permutations と同じ）"""
    assert (np.asarray(PERMS) == P3).all()
    idx, rs = pick(np.asarray(C, float)[None], np.asarray(P, float)[None])
    go = bool(rs[0] >= float(load()["thr"]))
    out = dict(score=round(float(rs[0]), 4), go=go, form=load()["form"])
    if go:
        Cn = np.asarray(C, float); Cn = Cn / Cn.sum()
        out.update(combos=["%d-%d-%d" % tuple(int(v) + 1 for v in P3[ci]) for ci in idx[0]],
                   probs=[round(float(Cn[ci]), 5) for ci in idx[0]])
    return out
