"""全部入り13点の25R線の並行記録（2026-12-20〜。表示・購入・本番の判定には使わない。ユーザーの返事「25R線を記録して」）。
- 連鎖（chain_v1）・改良形（rec_v3）・土台（今の確率 C）・Trio20・Margin13（着差補正の傾き）の120通りを、対数で重み付きに足して1に直す（重みは work/allin25.json）。
- 上位13点、線0.73709（2025年7〜12月で1日25R）、金額は確率の6乗に比例（1R 3,600円）。風4m超の見送りはしない（データ不足・場のライブ回収率の見送りは本番と同じ）。
- Trio20 が無い時は本番の混ぜた形の確率（CS）で線0.75265・5乗。本番が混ぜた形を使えなかった時は本番と同じ判定。Margin13 が無い時は傾きなし。
- 答え合わせ用に、各レースの締切前の最後の合わせた120通りを snapshots/allin25_p120/日付.json に残す。
- 2026-01-01〜10-18 の1回だけの採点：25.74R・的中81.01%・回収88.35%（本番 17.99R・81.70%・88.20%）。結果フォルダ boatrace/allin_model_2026-12-20
戻すとき：predict.py の ⑭ の行と refresh.sh の live_allin25 の行を消す（本番には影響しない）"""
import json, math, os
import numpy as np
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")
_M = None

def model():
    global _M
    if _M is None: _M = json.load(open(f"{W}/allin25.json", encoding="utf-8"))
    return _M

def _lg(x):
    return np.log(np.clip(np.asarray(x, float), 1e-12, 1))

def combine(pc, pr, C, T, m13q, CS):
    """pc 連鎖・pr 改良形・C 土台・T Trio20・m13q Margin13で補正した CS（どれも PERMS の並びの120通り）。CS は本番の混ぜた形"""
    w = model()["w"]
    z = np.zeros(120) if m13q is None else np.clip(_lg(m13q) - _lg(CS), -2, 2)   # Margin13 の傾き（定数の差は1に直すと消える）
    L = w["chain"] * _lg(pc) + w["rec"] * _lg(pr) + w["base"] * _lg(C) + w["t20"] * _lg(T) + w["m13"] * z
    L = L - L.max(); q = np.exp(L); return q / q.sum()

def stakes(p13, budget, k):
    n = len(p13); rest = int(budget // 100) - n
    w = [v ** k for v in p13]; tot = sum(w) or 1.0
    x = [rest * v / tot for v in w]; b = [math.floor(v) for v in x]
    left = rest - sum(b); rem = sorted(range(n), key=lambda i: (-round(x[i] - b[i], 9), i))
    for i in rem[:left]: b[i] += 1
    return [100 * (1 + v) for v in b]

def record(Q, CS, prod_thr, prod_ok, hard, pkind, PERMS):
    """Q：合わせた120通り（Trio20 が無ければ None）。CS：本番の120通り。hard：本番の見送り理由（風速は除いて判定する）"""
    m = model(); N = int(m["N"])
    if not prod_ok:
        P, thr, k, fb = np.asarray(CS, float) / np.sum(CS), float(prod_thr), 5.0, "prod"
    elif Q is None:
        P, thr, k, fb = np.asarray(CS, float) / np.sum(CS), float(m["thr_fb"]), float(m["k_fb"]), "no_t20"
    else:
        P, thr, k, fb = np.asarray(Q, float), float(m["thr"]), float(m["k"]), None
    hard2 = [f for f in (hard or []) if m.get("skip_wind") or not str(f).startswith("風速")] if prod_ok else (hard or [])
    o = np.argsort(-P, kind="stable")[:N]; p = P[o]; conf = float(p.sum())
    go = bool(conf >= thr and not hard2 and pkind == "main")
    out = dict(conf=round(conf, 5), thr=round(thr, 5), go=go, fb=fb)
    if go:
        out["combos"] = ["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]) for ci in o]
        out["stake"] = stakes([float(v) for v in p], float(m["budget"]), k)
    return out

def save_p120(day, jcd, rno, at, Q):
    d = os.path.join(ROOT, "snapshots", "allin25_p120"); os.makedirs(d, exist_ok=True); fn = f"{d}/{str(day)[:10]}.json"
    try: cur = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    except Exception: cur = {}
    cur[f"{int(jcd)}-{int(rno)}"] = dict(at=at, q=None if Q is None else [round(float(v), 5) for v in Q])
    json.dump(cur, open(fn, "w", encoding="utf-8"), separators=(",", ":"))
