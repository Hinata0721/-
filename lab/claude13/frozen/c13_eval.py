"""採点：上位13点・金額配分・的中率・回収率・1日のレース数（本番の bt_*_mix13p5 と同じ数え方。返還は数えない）"""
import math
import numpy as np, pandas as pd
from c13_model import PERMS

TRI = np.array(["%d-%d-%d" % tuple(v + 1) for v in PERMS])


def stakes(p, power=5.0, budget=3600, mode="fit"):
    """本番の prob5fit と同じ：全部に100円、残りを p**power の重みで100円単位（端数は大きい順）"""
    n = len(p); rest = int(budget // 100) - n
    if rest <= 0: return np.full(n, 100)
    w = p ** power; x = rest * w / w.sum(); b = np.floor(x).astype(int)
    left = rest - b.sum(); rem = np.lexsort((np.arange(n), -np.round(x - b, 9)))
    b[rem[:left]] += 1
    return 100 * (1 + b)


def top13(P, N=13):
    o = np.argsort(-P, axis=1)[:, :N]
    return o, np.take_along_axis(P, o, 1)


def eligible(X, R):
    """展示後（展示タイム6艇）・直前の風4m以下・結果あり"""
    xt = X.x_time.to_numpy().reshape(-1, 6)
    w = X.wind.to_numpy()[::6]
    return (np.isfinite(xt).all(1)) & (xt > 0).all(1) & np.isfinite(w) & (w <= 4) & R.ok.to_numpy()


def score(P, R, sel, power=5.0, budget=3600, N=13, ndays=None):
    """sel：買うレース（bool）。返り値：dict"""
    o, p = top13(P[sel], N)
    y = (R.y1.to_numpy() * 36 + R.y2.to_numpy() * 6 + R.y3.to_numpy())[sel]
    code = PERMS[:, 0] * 36 + PERMS[:, 1] * 6 + PERMS[:, 2]
    hitpos = (code[o] == y[:, None])
    pay = R.tri_pay.to_numpy()[sel]
    inv = ret = 0.0
    for r in range(len(o)):
        s = stakes(p[r], power, budget)
        inv += s.sum()
        h = np.where(hitpos[r])[0]
        if len(h): ret += s[h[0]] / 100 * pay[r]
    n = int(sel.sum())
    nd = ndays if ndays is not None else R.date[sel].nunique()
    return dict(n=n, per_day=n / nd if nd else 0, hit=float(hitpos.any(1).mean()) if n else 0, roi=ret / inv if inv else 0, inv=inv, ret=ret)


def thr_for(conf, days, per_day):
    """1日 per_day レースになる自信度の線"""
    k = int(round(per_day * days))
    s = np.sort(conf)[::-1]
    return float(s[min(k, len(s)) - 1]) if k > 0 else 1.0
