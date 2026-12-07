"""3連単の改良形の並行記録（2026-12-07 ユーザーの依頼「両方記録して」。表示・購入・本番の判定には使わない）。

本番の確率 C（120通り）を、レースごとの補正で並べ直した確率で上位13点を選び、金額は確率の5乗に比例（1レース3,600円・100円単位・最低100円）。
補正（work/rec_v3.json）：1着・2着・3着の位置ごとに、各艇の
  - 選手の強さの差（features の *_dev 9項目、学習データの標準偏差で割る）
  - 今節の機力（同じ場・同じモーターの、この節のそれより前のレースの展示タイム差の平均）
  - 進入の傾向（その選手の過去の、枠より内に入った割合・内に動いた平均コース数、外の艇の内に入る割合の最大）
  - 枠（2〜6号艇）・風速÷4×枠
の重みを足し、本番の log C に係数を掛けたものに加える（条件付きロジット）。
学習：2025-07〜2026-11 の本番の予想（混ぜた形）と結果。基準 thr は 2026年1〜11月で1日18Rになる値。
過去の検証（2025-07〜12で学び、2026-01〜11で試す）：18.7R/日・的中81.4%・回収89.6%（本番の形は同じ期間で的中80.9%前後・回収85.5%前後）。
見送りの条件（データ不足・風速4m超・場のライブ成績）は本番と同じ。"""
import json, math, os
import numpy as np, pandas as pd

ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")
_M = None


def model():
    global _M
    if _M is None:
        _M = json.load(open(f"{W}/rec_v3.json", encoding="utf-8"))
    return _M


def trend(kb_hist, day, bb_today, bi_today):
    """今日のレースの各艇の (今節の機力, 内に入る割合, 内に動いた平均) を返す。{(jcd, rno, lane): (mt_dev, fr_rate, sh_avg)}
    kb_hist：その日より前の成績（features.load の kb）。bb_today：今日の番組表の艇（jcd, rno, lane, toban, motor）。
    bi_today：{(jcd, rno): 直前情報}（今日のそれより前のレースの展示タイムに使う）。"""
    day = pd.Timestamp(day)
    bt = bb_today[["jcd", "rno", "lane", "toban", "motor"]].copy()
    for c in ("jcd", "rno", "lane"): bt[c] = bt[c].astype(int)
    bt["motor"] = pd.to_numeric(bt.motor, errors="coerce"); bt["toban"] = pd.to_numeric(bt.toban, errors="coerce")
    # 進入の傾向（選手ごと・その日より前のすべての日）
    h = kb_hist[["toban", "lane", "course"]].copy()
    h["course"] = pd.to_numeric(h.course, errors="coerce"); h = h.dropna(subset=["course"])
    h["fr"] = (h.course < h.lane).astype(float); h["sh"] = (h.lane - h.course).clip(lower=0)
    agg = h.groupby("toban").agg(fr=("fr", "sum"), sh=("sh", "sum"), one=("fr", "size"))
    # 今節の機力：過去の日の展示タイム差（レースの中央値との差）
    pairs = set(zip(bt.jcd, bt.motor.fillna(-1).astype(int)))
    k = kb_hist[["date", "jcd", "rno", "motor_no", "ex_time"]].copy()
    k["ex_time"] = pd.to_numeric(k.ex_time, errors="coerce")
    k["exd"] = k.ex_time - k.groupby(["date", "jcd", "rno"]).ex_time.transform("median")
    k = k.dropna(subset=["motor_no"]); k["motor_no"] = k.motor_no.astype(int)
    k = k[[p in pairs for p in zip(k.jcd, k.motor_no)]]
    past = {}
    for (jcd, mno), g in k.groupby(["jcd", "motor_no"]):
        ds = sorted(set(g.date), reverse=True); prev = day; chain = []
        for d in ds:
            if (prev - d).days > 2: break
            chain.append(d); prev = d
        sel = g[g.date.isin(chain)]
        past[(int(jcd), int(mno))] = (float(sel.exd.fillna(0).sum()), float(sel.exd.notna().sum()))
    # 今日のそれより前のレース（直前情報の展示タイム）
    today = {}
    for (jcd, rno), info in (bi_today or {}).items():
        boats = (info or {}).get("boats") or {}
        ex = {int(l): (boats.get(l) or boats.get(str(l)) or {}).get("ex_time") for l in range(1, 7)}
        vals = [v for v in ex.values() if v is not None]
        if not vals: continue
        med = float(np.median(vals))
        for _, b in bt[(bt.jcd == int(jcd)) & (bt.rno == int(rno))].iterrows():
            v = ex.get(int(b.lane))
            if v is not None and pd.notna(b.motor):
                today.setdefault((int(jcd), int(b.motor)), []).append((int(rno), float(v) - med))
    out = {}
    for _, b in bt.iterrows():
        jcd, rno, lane = int(b.jcd), int(b.rno), int(b.lane)
        s, n = (0.0, 0.0)
        if pd.notna(b.motor):
            s, n = past.get((jcd, int(b.motor)), (0.0, 0.0))
            for r_, e_ in today.get((jcd, int(b.motor)), []):
                if r_ < rno: s += e_; n += 1
        mt = s / n if n > 0 else 0.0
        a = agg.loc[b.toban] if pd.notna(b.toban) and b.toban in agg.index else None
        fr, sh, one = (float(a.fr), float(a.sh), float(a.one)) if a is not None else (0.0, 0.0, 0.0)
        out[(jcd, rno, lane)] = (mt, (fr + 0.5) / (one + 20), (sh + 0.5) / (one + 20))
    return out


def probs(C, rows, wind, tr, jcd, rno, PERMS):
    """補正した120通りの確率。rows：{艇番: 特徴量の行}、tr：trend() の結果"""
    m = model(); fe = m["fe"]; nf = len(fe); k = int(m["k"]); w = np.array(m["w"], float)
    X = np.zeros((6, k))
    for l in range(1, 7):
        r = rows.get(l)
        for j, (c, sd) in enumerate(zip(fe, m["fe_sd"])):
            v = r.get(c) if r is not None else None
            X[l - 1, j] = 0.0 if v is None or pd.isna(v) else float(v) / sd
        mt, fr, sh = tr.get((jcd, rno, l), (0.0, None, None))
        s0, s1, s2 = m["tr_scale"]
        X[l - 1, nf] = mt / s0
        X[l - 1, nf + 1] = (fr or 0.0) / s1
        X[l - 1, nf + 3] = (sh or 0.0) / s2
    for l in range(5): X[l, nf + 2] = X[l + 1:, nf + 1].max()
    for l in range(2, 7):
        X[l - 1, nf + 4 + l - 2] = 1.0
        X[l - 1, nf + 9 + l - 2] = float(wind or 0) / 4.0
    s = w[-1] * np.log(np.clip(C, 1e-9, 1))
    for p in range(3):
        u = X @ w[p * k:(p + 1) * k]; s = s + u[PERMS[:, p]]
    s = s - s.max(); e = np.exp(s)
    return e / e.sum()


def record(C, rows, wind, tr, jcd, rno, PERMS, hard, pkind):
    m = model(); C2 = probs(C, rows, wind, tr, jcd, rno, PERMS)
    o = np.argsort(-C2)[:int(m["N"])]; p = C2[o]; conf = float(p.sum())
    go = bool(conf >= float(m["thr"]) and not hard and pkind == "main" and (wind or 0) <= m.get("max_wind", 4))
    out = dict(conf=round(conf, 5), thr=round(float(m["thr"]), 5), go=go)
    if go:
        ww = p ** float(m["power"]); ww = ww / ww.sum(); bud = float(m["budget"])
        out["combos"] = ["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]) for ci in o]
        out["stake"] = [int(max(100, math.floor(bud * x / 100 + 0.5) * 100)) for x in ww]
    return out
