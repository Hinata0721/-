"""選手の直近24走・モーターの直近12走を1走ずつ持っておく表（sim56 の新しい版が使う）。学習の make6.py と同じ数え方。前日までの走りだけ"""
import numpy as np
P3 = None; NF = 25
def starts(D, P):
    """終わった1日分の全レース → 1走ごとの中身 (n,6,25) と、数えていい走りか"""
    fin, crs, st, q, tech = D["fin"], D["crs"], D["st"], D["q"], np.nan_to_num(D["tech"]); n = len(fin); has = np.isfinite(fin); hm = np.isfinite(q[:, 0]); q0 = np.nan_to_num(q)
    M1 = np.stack([q0[:, P[:, 0] == i].sum(1) for i in range(6)], 1); M3 = np.stack([q0[:, (P == i).any(1)].sum(1) for i in range(6)], 1); M1 = np.where(hm[:, None], M1, [.55, .14, .12, .10, .06, .03]); M3 = np.where(hm[:, None], M3, .5)
    s = np.where(np.abs(st) < .6, (st - .15) / .06, np.nan); ex = np.where((D["ex"] > 5) & (D["ex"] < 9), D["ex"], np.nan); exd = (ex - np.nanmean(ex, 1, keepdims=True)) / .05; es = np.where(np.abs(D["est"]) < .7, D["est"] / .1, np.nan); n1 = np.where(D["n1"] > 0, D["n1"], np.nan); opp = np.nanmean(n1, 1, keepdims=True) - 5.2
    L = np.tile(np.arange(6), (n, 1)); f1 = fin == 1; inner = np.concatenate([np.full((n, 1), np.nan), s[:, :-1]], 1) - s
    F = [has, np.where(has, (np.minimum(fin, 7) - 3.5) / 2, np.nan), f1, fin <= 2, fin <= 3, (f1 - M1) * 2, ((fin <= 3) - M3) * 2, np.log(np.clip(M1, .005, 1)) + 2, s, inner / 1.5, exd, es, crs - 1 - L, opp + 0 * fin, np.repeat(D["wind"][:, None] / 3 - 1, 6, 1), np.repeat(hm[:, None], 6, 1)] + [f1 & (tech[:, None] == c) for c in (1, 2, 3, 4, 5)] + [(~f1) & (tech[:, None] == c) & has for c in (1, 2, 3, 4)]
    return np.clip(np.nan_to_num(np.stack([np.asarray(x, np.float32) for x in F], 2)), -5, 5).astype(np.float16), has

class Recent:
    def __init__(s): s.t = {k: dict(F=np.zeros((n, L, NF), np.float16), d=np.zeros((n, L), np.int32), l=np.zeros((n, L), np.int8), j=np.zeros((n, L), np.int8)) for k, n, L in (("R", 10000, 24), ("M", 25000, 12))}; s.through = 0
    def push(s, k, i, F, d, l, j):
        t = s.t[k]
        for a, v in (("F", F), ("d", d), ("l", l), ("j", j)): t[a][i, 1:] = t[a][i, :-1].copy(); t[a][i, 0] = v
    def update(s, D, P):
        F, has = starts(D, P); mk = D["jcd"] * 1000
        for n in np.lexsort((D["rno"], D["jcd"])):
            for l in range(6):
                if not has[n, l]: continue
                if D["rid"][n, l] > 0: s.push("R", D["rid"][n, l], F[n, l], D["ord"], l, D["jcd"][n])
                if D["mot"][n, l] > 0: s.push("M", mk[n] + D["mot"][n, l], F[n, l], D["ord"], l, D["jcd"][n])
        s.through = D["day"]
    def get(s, D, i):
        """レース i の6艇 → [(中身, 日数・枠・場, 枠番号, 有無)] ×2"""
        o = []
        for k, ix in (("R", D["rid"][i]), ("M", D["jcd"][i] * 1000 + D["mot"][i])):
            t = s.t[k]; m = (t["d"][ix] > 0) & (ix > 0)[:, None]; dd = np.clip(D["ord"] - t["d"][ix], 0, 400); l = t["l"][ix]; same = l == np.arange(6)[:, None]
            rel = np.stack([np.log1p(dd) / 3 - 1, dd < 8, same, t["j"][ix] == D["jcd"][i]], -1).astype(np.float32); o.append((t["F"][ix].astype(np.float32) * m[..., None], rel, l + same * 6, m))
        return o
    def save(s, fn):
        o = {}
        for k, t in s.t.items(): r = np.where((t["d"] > 0).any(1))[0]; o[k + "i"] = r.astype(np.int32); o.update({k + a: v[r] for a, v in t.items()})
        np.savez_compressed(fn, through=s.through, **o)
    @classmethod
    def load(cls, fn):
        s = cls(); z = np.load(fn, allow_pickle=False); s.through = int(z["through"])
        for k, t in s.t.items():
            for a in t: t[a][z[k + "i"]] = z[k + a]
        return s
