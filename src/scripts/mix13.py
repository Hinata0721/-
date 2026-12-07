"""3連単の「連鎖＋改良形を混ぜた形」の並行記録（2026-12-08〜。ユーザーの依頼「最適解の混ぜ方をして本番で使えるようにして」。表示・購入・本番の判定には使わない）。

連鎖モデル（chain_v1.probs）と改良形（rec_v3.probs）の120通りの確率を、w_chain : 1-w_chain で平均した確率の上位13点。
金額は確率の5乗に比例（1レース3,600円・100円単位・最低100円）。設定は work/mix13.json。
- 割合 w_chain=0.65：2025-07〜12 を7〜9月・10〜12月に分け、反対側で学んだ連鎖・改良形の確率で当てはまり（対数尤度）が最大になる値。2026年は使っていない。
- 基準 thr：連鎖・改良形と同じ決め方（本番の重みの確率で、2026年1〜11月に1日18Rになる値）。
- 見送りの条件（データ不足・風速4m超）は本番と同じ。"""
import json, math, os
import numpy as np

ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")
_M = None


def model():
    global _M
    if _M is None:
        _M = json.load(open(f"{W}/mix13.json", encoding="utf-8"))
    return _M


def probs(Pc, Pr):
    """連鎖の確率 Pc と改良形の確率 Pr（どちらも120通り）を混ぜる"""
    m = model(); w = float(m["w_chain"])
    P = w * np.asarray(Pc, float) + (1 - w) * np.asarray(Pr, float)
    return P / P.sum()


def record(Pc, Pr, wind, PERMS, hard, pkind):
    m = model(); P = probs(Pc, Pr); N = int(m["N"])
    o = np.argsort(-P)[:N]; p = P[o]; conf = float(p.sum()); thr = float(m["thr"])
    go = bool(conf >= thr and not hard and pkind == "main" and (wind or 0) <= m.get("max_wind", 4))
    out = dict(conf=round(conf, 5), thr=round(thr, 5), go=go)
    if go:
        ww = p ** float(m["power"]); ww = ww / ww.sum(); bud = float(m["budget"])
        out["combos"] = ["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]) for ci in o]
        out["stake"] = [int(max(100, math.floor(bud * x / 100 + 0.5) * 100)) for x in ww]
    return out
