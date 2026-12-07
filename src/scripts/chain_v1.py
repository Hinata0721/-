"""3連単の連鎖モデルの並行記録（2026-12-08〜。ユーザーの依頼「本番にも使えるくらいに仕上げて」。表示・購入・本番の判定には使わない）。

本番の確率 C（120通り）を、改良形（rec_v3）と同じ「1着・2着・3着の位置ごとの補正」に加えて、
  - 展示（展示ST・展示の進入で枠から動いた数・チルト）、F持ち（過去180日のF回数）・事故率（過去365日）・直近10走のSTの平均とばらつき
  - 1着→2着→3着のつながり：1着と2着・2着と3着・1着と3着の枠の組み合わせの表と、水面（淡水・汽水・海水）ごとの1着→2着の枠の表
を足して並べ直す（条件付きロジット）。上位13点と上位20点の2つを記録。金額は確率の5乗に比例（1レース3,600円・100円単位・最低100円）。
重みは work/chain_v1.json（学習：2025-07〜2026-11 の本番の予想と結果。2025-07〜12 で学んで 2026-01〜11 で試した検証は下）。
  13点：18.4R/日・的中81.8%・回収89.1%、20点：18.5R/日・的中89.3%・回収86.3%（同じ期間の本番13点は的中81.1%・回収85.3%）
見送りの条件（データ不足・風速4m超・展示なし）は改良形と同じ。"""
import json, math, os
import numpy as np, pandas as pd

ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")
_M = None
NCOL = ["f180", "acc365", "st10", "st10sd", "xst", "mv", "tilt"]
DEV = {"f180", "acc365", "st10", "st10sd", "xst", "tilt"}


def model():
    global _M
    if _M is None:
        _M = json.load(open(f"{W}/chain_v1.json", encoding="utf-8"))
    return _M


def hist(kb_hist, day, tobans):
    """選手ごとの (f180, acc365, st10, st10sd)。kb_hist：その日より前の成績（finish_raw, st_race を含む）"""
    day = pd.Timestamp(day)
    k = kb_hist[["date", "rno", "toban", "finish_raw", "st_race"]].copy()
    k["toban"] = pd.to_numeric(k.toban, errors="coerce")
    k = k[k.toban.isin(set(tobans)) & (k.date < day)]
    fr = k.finish_raw.astype(str)
    k["isF"] = (fr == "F").astype(int); k["isA"] = fr.str.match(r"^(F|L|S)").astype(int)
    a = k[k.date > day - pd.Timedelta(days=180)].groupby("toban").isF.sum()
    b = k[k.date > day - pd.Timedelta(days=365)].groupby("toban").agg(nA=("isA", "sum"), n=("isA", "size"))
    s = k[k.st_race.notna()].sort_values(["date", "rno"]).groupby("toban").st_race.apply(lambda v: v.values[-10:])
    out = {}
    for t in tobans:
        f180 = float(a.get(t, 0))
        nA, n = (float(b.loc[t, "nA"]), float(b.loc[t, "n"])) if t in b.index else (0.0, 0.0)
        v = s.get(t)
        st10 = float(np.mean(v)) if v is not None and len(v) >= 3 else None
        st10sd = float(np.std(v, ddof=1)) if v is not None and len(v) >= 3 else None
        out[t] = (f180, nA / (n + 20), st10, st10sd)
    return out


def boat_extra(info, tob, hs):
    """艇ごとの NCOL の値（足りないものは None）。info：直前情報、tob：{枠: 登番}、hs：hist() の結果"""
    st = (info or {}).get("st") or {}; boats = (info or {}).get("boats") or {}
    out = {}
    for l in range(1, 7):
        s = st.get(l) or st.get(str(l)) or {}; b = boats.get(l) or boats.get(str(l)) or {}
        h = hs.get(tob.get(l), (None, None, None, None))
        xc = s.get("course")
        out[l] = dict(f180=h[0], acc365=h[1], st10=h[2], st10sd=h[3], xst=s.get("st"),
                      mv=(max(-3, min(3, l - int(xc))) if xc is not None else None), tilt=b.get("tilt"))
    return out


def probs(C, rows, wind, tr, extra, jcd, rno, PERMS):
    """補正した120通りの確率。rows：{艇番: 特徴量の行}、tr：rec_v3.trend() の結果、extra：boat_extra() の結果"""
    m = model(); fe = m["fe"]; nf = len(fe); k = int(m["k"])
    X = np.zeros((6, k))
    for l in range(1, 7):
        r = rows.get(l)
        for j, (c, sd) in enumerate(zip(fe, m["fe_sd"])):
            v = r.get(c) if r is not None else None
            X[l - 1, j] = 0.0 if v is None or pd.isna(v) else float(v) / sd
        mt, fr, sh = tr.get((jcd, rno, l), (0.0, None, None))
        s0, s1, s2 = m["tr_scale"]
        X[l - 1, nf] = mt / s0; X[l - 1, nf + 1] = (fr or 0.0) / s1; X[l - 1, nf + 3] = (sh or 0.0) / s2
    for l in range(5): X[l, nf + 2] = X[l + 1:, nf + 1].max()
    for l in range(2, 7):
        X[l - 1, nf + 4 + l - 2] = 1.0
        X[l - 1, nf + 9 + l - 2] = float(wind or 0) / 4.0
    base = nf + 14
    for j, c in enumerate(NCOL):
        v = np.array([np.nan if extra[l][c] is None else float(extra[l][c]) for l in range(1, 7)])
        if c in DEV and np.isfinite(v).any(): v = v - np.nanmean(v)
        X[:, base + j] = np.nan_to_num(v / m["nf_sd"][c])
    Wt = np.array(m["W"], float); s = float(m["alpha"]) * np.log(np.clip(C, 1e-9, 1))
    for p in range(3):
        u = X @ Wt[p]; s = s + u[PERMS[:, p]]
    p12 = PERMS[:, 0] * 6 + PERMS[:, 1]; p23 = PERMS[:, 1] * 6 + PERMS[:, 2]; p13 = PERMS[:, 0] * 6 + PERMS[:, 2]
    s = s + np.array(m["T12"])[p12] + np.array(m["T23"])[p23] + np.array(m["T13"])[p13]
    wt = int(m["water"].get(str(int(jcd)), 2)); s = s + np.array(m["TW"])[wt][p12]
    s = s - s.max(); e = np.exp(s)
    return e / e.sum()


def record(C, rows, wind, tr, extra, jcd, rno, PERMS, hard, pkind):
    m = model(); C2 = probs(C, rows, wind, tr, extra, jcd, rno, PERMS)
    order = np.argsort(-C2); out = {}
    for N in (13, 20):
        o = order[:N]; p = C2[o]; conf = float(p.sum()); thr = float(m["thr"][str(N)])
        go = bool(conf >= thr and not hard and pkind == "main" and (wind or 0) <= m.get("max_wind", 4))
        d = dict(conf=round(conf, 5), thr=round(thr, 5), go=go)
        if go:
            ww = p ** float(m["power"]); ww = ww / ww.sum(); bud = float(m["budget"])
            d["combos"] = ["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]) for ci in o]
            d["stake"] = [int(max(100, math.floor(bud * x / 100 + 0.5) * 100)) for x in ww]
        out["n%d" % N] = d
    return out
