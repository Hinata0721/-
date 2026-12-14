"""本番×Trio20 の20R版（13点）の並行記録（2026-12-14〜。表示・購入・本番の判定には使わない。ユーザーの選択「まず横で記録」）。
- 本番の混ぜた形の120通りの確率 CS と、Trio20 の120通りの確率を、幾何平均（半々）で混ぜて1に直す。上位13点、線0.73898（2025年7〜12月で1日20R）、
  金額は確率の6乗に比例（13点すべて100円以上・1R 3,600円）。設定は work/pool20.json
- Trio20 が出せない（展示不足・風・出走表・エラー）か、本番が混ぜた形を使えなかったレースは、本番と同じ13点・同じ線・確率の5乗（fb=True）
- 答え合わせ用に、各レースの締切前の最後の本番120通りと Trio20 120通りを snapshots/pool20_p120/日付.json に残す（refresh の「データをコミット」が snapshots を丸ごとコミットするため）
- 2026-01-01〜10-18 の1回だけの採点：20.0R・的中81.76%・回収88.87%（本番 17.99R・81.70%・88.20%）。結果フォルダ boatrace/pool_prod_trio20_2026-12-14
戻すとき：predict.py の ⑬ の行と refresh.sh の live_pool20 の行を消す（本番には影響しない）"""
import json, math, os
import numpy as np
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")
_M = None

def model():
    global _M
    if _M is None: _M = json.load(open(f"{W}/pool20.json", encoding="utf-8"))
    return _M

def t20_in_perms(p_label, PERMS):
    """Trio20 の120通り（trio20pkg の LABEL の並び）を本番の並び（PERMS）に並べ替える"""
    from trio20pkg.network import LOOKUP
    idx = [LOOKUP["%d-%d-%d" % tuple(int(v) + 1 for v in p)] for p in PERMS]
    q = np.asarray(p_label, float)[idx]
    return q / q.sum()

def mix(CS, T, a):
    p = np.clip(np.asarray(CS, float), 1e-12, 1); t = np.clip(np.asarray(T, float), 1e-12, 1)
    q = np.exp(a * np.log(p) + (1 - a) * np.log(t)); return q / q.sum()

def stakes(p13, budget, k):
    n = len(p13); rest = int(budget // 100) - n
    w = [v ** k for v in p13]; tot = sum(w) or 1.0
    x = [rest * v / tot for v in w]; b = [math.floor(v) for v in x]
    left = rest - sum(b); rem = sorted(range(n), key=lambda i: (-round(x[i] - b[i], 9), i))
    for i in rem[:left]: b[i] += 1
    return [100 * (1 + v) for v in b]

def record(CS, T, prod_thr, prod_ok, hard, pkind, wind, PERMS):
    """CS：本番の120通り（PERMS の並び）。T：Trio20 の120通り（PERMS の並び）か None。prod_ok：本番が混ぜた形を使えたか"""
    m = model(); N = int(m["N"])
    pooled = T is not None and prod_ok
    P = mix(CS, T, float(m["a"])) if pooled else np.asarray(CS, float) / np.sum(CS)
    thr = float(m["thr"]) if pooled else float(prod_thr); k = float(m["k"]) if pooled else 5.0
    o = np.argsort(-P, kind="stable")[:N]; p = P[o]; conf = float(p.sum())
    go = bool(conf >= thr and not hard and pkind == "main" and (wind if wind is not None else 0) <= m.get("max_wind", 4))
    out = dict(conf=round(conf, 5), thr=round(thr, 5), go=go, fb=not pooled)
    if go:
        out["combos"] = ["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]) for ci in o]
        out["stake"] = stakes([float(v) for v in p], float(m["budget"]), k)
    return out

def save_p120(day, jcd, rno, at, CS, T):
    """答え合わせ用：そのレースの最新の本番120通りと Trio20 120通り（PERMS の並び、小数5桁）。同じレースは上書き"""
    d = os.path.join(ROOT, "snapshots", "pool20_p120"); os.makedirs(d, exist_ok=True); fn = f"{d}/{str(day)[:10]}.json"
    try: cur = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    except Exception: cur = {}
    cur[f"{int(jcd)}-{int(rno)}"] = dict(at=at, prod=[round(float(v), 5) for v in CS],
                                         t20=None if T is None else [round(float(v), 5) for v in T])
    json.dump(cur, open(fn, "w", encoding="utf-8"), separators=(",", ":"))
