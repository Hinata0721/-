"""予想・見送りの「理由」を作る（2026-12-02）。

ここで出す理由は、実際の判断に使った数字だけから作る（推測や後付けの理由は出さない）。
- 1着の本命と相手：本番の勝率モデル（LightGBM）の各艇の確率と、各艇の予想への寄与（SHAP 値、predict(pred_contrib=True)）。
  寄与は同じ種類の項目（例：全国勝率・その差・順位）をまとめて足し、その艇の確率を押し上げた順に出す。
- おすすめ／見送り：レース選びの点数（select2.py の一次式）を項目ごとの寄与に分けたもの、風速などの見送り条件とその値。
predict.py から呼ぶ。失敗しても予想は止めない（呼び出し側で try）。
"""
import math
import numpy as np

# 勝率モデルの項目を、人が読む「決め手」の単位にまとめる
GROUPS = [
    ("lane", ["lane", "vc_win"]),
    ("course", ["rc_win", "rc_top2", "rc_top3", "rc_n", "rc_win_dev", "rc_win_rank", "rc_win_gap"]),
    ("ability", ["cls_n", "cls_n_dev", "nat_win", "nat_win_dev", "nat_win_rank", "nat_win_gap", "nat_2", "nat_2_dev", "nat_2_gap"]),
    ("local", ["loc_win", "loc_2", "loc_win_dev"]),
    ("motor", ["motor_2", "motor_2_dev", "motor_2_rank"]),
    ("boat", ["boat_2", "boat_2_dev"]),
    ("exhibit", ["ex_time", "ex_rank", "ex_diff", "ex_dev"]),
    ("start", ["rc_st", "avg_st", "rc_st_dev", "rc_st_rank", "avg_st_dev", "avg_st_rank", "rcst_st_one"]),
    ("flying", ["f_rate"]),
    ("series", ["ser_n", "ser_avg", "ser_pts", "ser_pts_dev", "ser_pts_rank"]),
    ("body", ["weight", "age"]),
    ("water", ["wind", "wave"]),
    ("tide", ["tide_lvl", "tide_trend"]),
    ("venue", ["jcd", "v_c1_90", "v_nige_90", "v_sashi_90", "v_makuri_90", "v_pay_90", "v_man_90", "v_c1_series",
               "v_wind_month", "v_newmotor", "v_water", "v_tidal"]),
]
G_OF = {f: k for k, fs in GROUPS for f in fs}
CLS = {4: "A1", 3: "A2", 2: "B1", 1: "B2"}


def _num(v):
    try:
        v = float(v)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _pct(v, d=0):
    return "—" if v is None else f"{v * 100:.{d}f}%"


def _rank(g, col, lane, asc=False):
    """6艇の中での順位（同じ値は同じ順位）。値がない艇は数えない"""
    vals = {int(r.lane): _num(r[col]) for _, r in g.iterrows()}
    me = vals.get(lane)
    if me is None:
        return None
    others = [v for v in vals.values() if v is not None]
    return 1 + sum(1 for v in others if (v < me if asc else v > me))


def factor_text(key, r, g, venue):
    """まとめた項目の、その艇の実際の値を短い日本語で"""
    lane = int(r.lane)
    v = lambda c: _num(r.get(c)) if hasattr(r, "get") else _num(getattr(r, c, None))
    if key == "lane":
        return f"{lane}号艇の枠（{venue}の{lane}コース1着率 {_pct(v('vc_win'))}）"
    if key == "course":
        n = int(v("rc_n") or 0)
        if n == 0:
            return f"{lane}コースで走った記録なし"
        return f"{lane}コースでの1着率 {_pct(v('rc_win'))}・3着内率 {_pct(v('rc_top3'))}（過去{n}走・6艇中{_rank(g, 'rc_win', lane)}位）"
    if key == "ability":
        c = CLS.get(int(v("cls_n") or 0), "")
        return f"{c}級・全国勝率 {v('nat_win'):.2f}（6艇中{_rank(g, 'nat_win', lane)}位）" if v("nat_win") is not None else f"{c}級"
    if key == "local":
        return f"当地勝率 {v('loc_win'):.2f}" if (v("loc_win") or 0) > 0 else "当地での出走記録なし"
    if key == "motor":
        m = v("motor_2")
        return f"モーター2連率 {m:.1f}%（6艇中{_rank(g, 'motor_2', lane)}位）" if m and m > 0 else "新モーター（2連率 0.00）"
    if key == "boat":
        b = v("boat_2")
        return f"ボート2連率 {b:.1f}%（6艇中{_rank(g, 'boat_2', lane)}位）" if b is not None else "ボート2連率"
    if key == "exhibit":
        t = v("ex_time")
        if t is None:
            return "展示タイム（まだ出ていない）"
        d = v("ex_diff") or 0
        return f"展示タイム {t:.2f}（6艇中{_rank(g, 'ex_time', lane, asc=True)}位" + (f"・トップと{d:.2f}差）" if d > 0 else "）")
    if key == "start":
        a, c = v("avg_st"), v("rc_st")
        return f"平均スタート {a:.2f}（6艇中{_rank(g, 'avg_st', lane, asc=True)}位）・{lane}コースでの平均スタート {c:.2f}" if a is not None and c is not None else "スタートの記録"
    if key == "flying":
        return "フライングの記録（過去の出走に対する割合）"
    if key == "series":
        n = int(v("ser_n") or 0)
        return f"今節 {n}走・平均着順 {v('ser_avg'):.1f}" if n else "今節はまだ出走なし"
    if key == "body":
        w, a = v("weight"), v("age")
        return f"体重 {w:.0f}kg・{a:.0f}歳" if w is not None and a is not None else "体重・年齢"
    if key == "water":
        w, wv = v("wind"), v("wave")
        return f"風 {w:.0f}m・波 {wv:.0f}cm" if w is not None and wv is not None else "風・波"
    if key == "tide":
        lv = v("tide_lvl")
        return f"潮位（平均より{lv:+.0f}cm）" if lv is not None else "潮位"
    if key == "venue":
        c1 = v("v_c1_90")
        return f"{venue}の水面の傾向（1コース1着率 直近90日 {_pct(c1)}）" if c1 is not None else f"{venue}の水面の傾向"
    return key


def boat_factors(contrib, feats, r, g, venue):
    """1艇分の寄与（feats の順、最後は基準値）をまとめて [(key, 寄与, 文)]、寄与の大きい順"""
    s = {}
    for f, c in zip(feats, contrib[:len(feats)]):
        k = G_OF.get(f, "other")
        s[k] = s.get(k, 0.0) + float(c)
    out = [(k, round(c, 3), factor_text(k, r, g, venue)) for k, c in s.items() if k != "other"]
    return sorted(out, key=lambda x: -x[1])


# レース選びの点数（select2）の項目
S2_LABEL = {
    "lcb": "12点の確率の合計（自信度）",
    "lcn": "12点で当たる見込み（2着3着の並び補正後）",
    "c6": "上位6点の確率の合計",
    "t1": "1番目の買い目の確率",
    "w1": "1着確率トップの艇",
    "w2": "1着確率2番手の艇",
    "w3": "1着確率3番手の艇",
    "ent": "1着確率の散らばり",
}


def s2_parts(P, C, cfg):
    """select2 の点数を項目ごとの寄与に分ける。返り値：(点数, [dict(key,label,value,eff)], 並び補正後の見込みの必要値)"""
    import select2 as S2
    W = np.atleast_2d(np.asarray(P, float)); Cc = np.atleast_2d(np.asarray(C, float))
    X = S2.features(W, Cc, S2.cond_probs(W, cfg["cond"]))[0]
    mu, sd, coef = np.array(cfg["mu"]), np.array(cfg["sd"]), np.array(cfg["coef"])
    eff = (X - mu) / sd * coef[1:]
    score = float(eff.sum() + coef[0])
    sig = lambda z: 1 / (1 + math.exp(-z))
    parts = []
    for k, x, e in zip(S2.FEATS, X, eff):
        val = _pct(sig(x), 1) if k in ("lcb", "lcn") else (f"{x:.2f}" if k == "ent" else _pct(float(x), 1))
        parts.append(dict(key=k, label=S2_LABEL.get(k, k), value=val, eff=round(float(e), 3)))
    need = None
    i = S2.FEATS.index("lcn")
    if coef[1 + i] > 0 and score < cfg["thr"]:
        z = X[i] + (cfg["thr"] - score) * sd[i] / coef[1 + i]
        need = dict(now=_pct(sig(X[i]), 1), need=_pct(sig(z), 1))
    return score, parts, need


def build(item, P, C, g, contrib, feats, combos, kind, s2cfg, cfg, near_min=35, venue=""):
    """1レース分の理由。item は predict.py のレース（state・flags・weather・evidence などが入った後）"""
    P = np.asarray(P, float)
    order = list(np.argsort(-P))
    axis, l2 = int(order[0]) + 1, int(order[1]) + 1
    rows = {int(r.lane): r for _, r in g.iterrows()}
    names = {e["lane"]: e.get("name") for e in item.get("entries", [])}
    ex = dict(model=kind)

    # 1着の本命：確率と、その確率を押し上げた／下げた項目
    ax = dict(lane=axis, name=names.get(axis), p=round(float(P[axis - 1]), 4), second=l2, p2=round(float(P[l2 - 1]), 4))
    if contrib is not None:
        fa = boat_factors(contrib[axis - 1], feats, rows[axis], g, venue)
        ax["plus"] = [t for k, c, t in fa if c > 0.05][:3]
        mi = [t for k, c, t in fa[::-1] if c < -0.1][:1]
        ax["minus"] = mi
    ex["axis"] = ax

    # 2着・3着の相手：上位12点の2着・3着に何回入っているか
    cnt = {}
    for cb in combos:
        a, b, c = (int(x) for x in cb.split("-"))
        for l in (b, c):
            cnt[int(l)] = cnt.get(int(l), 0) + 1
    partners = []
    for l, n in sorted(cnt.items(), key=lambda kv: (-kv[1], -P[kv[0] - 1]))[:3]:
        if l == axis:
            continue
        pt = dict(lane=l, name=names.get(l), n=n, p=round(float(P[l - 1]), 4))
        if contrib is not None:
            fl = boat_factors(contrib[l - 1], feats, rows[l], g, venue)
            pt["top"] = next((t for k, c, t in fl if c > 0 and k != "lane"), None)
        partners.append(pt)
    ex["partners"] = partners
    ex["axis_in"] = sum(1 for cb in combos if cb.startswith(f"{axis}-"))

    # 判定：条件と実際の値
    w = item.get("weather") or {}
    ev = item.get("evidence") or {}
    rows_d = []
    if kind == "noex":
        exn = ev.get("ex_n") or 0
        if item.get("skip_kind") == "fetchfail":
            rs = (ev.get("fetch") or {}).get("beforeinfo") or "公式ページを読み込めませんでした"
            rows_d.append(dict(label="公式の直前情報", value="取得失敗", rule="締切まで5分ごとに取り直す", ok=False, note=rs))
        elif not item.get("near"):
            rows_d.append(dict(label="展示タイム", value="取得前", rule=f"締切の{near_min}分前から取得", ok=False))
        else:
            rows_d.append(dict(label="展示タイム", value=f"{exn}/6艇", rule="6艇そろうと本番の予想", ok=False))
            rows_d.append(dict(label="水面気象（風・波）", value="あり" if ev.get("wind") is not None and ev.get("wave") is not None else "まだ出ていない", rule="そろうと本番の予想", ok=ev.get("wind") is not None and ev.get("wave") is not None))
    else:
        rows_d.append(dict(label="展示タイム・水面気象", value="6艇そろった", rule="本番の予想で判定", ok=True))
    score = need = None; parts = []
    sel2 = cfg.get("select") == "select2" and s2cfg
    if sel2:
        try:
            score, parts, need = s2_parts(P, C, s2cfg)
        except Exception:
            score = None
    if kind != "noex":
        if sel2 and score is not None:
            thr = float(s2cfg["thr"])
            rows_d.append(dict(label="レース選びの点数", value=f"{score:.2f}", rule=f"基準 {thr:.2f} 以上", ok=score >= thr))
        else:
            thr = float(cfg["thr"])
            rows_d.append(dict(label="自信度", value=_pct(item.get("conf"), 1), rule=f"基準 {_pct(thr, 1)} 以上", ok=(item.get("conf") or 0) >= thr))
        mw = cfg.get("max_wind")
        if mw is not None and w.get("wind") is not None:
            rows_d.append(dict(label="風速", value=f"{w.get('wind')}m", rule=f"基準 {mw}m 以下", ok=(w.get("wind") or 0) <= mw))
        for f in item.get("flags") or []:
            if f.startswith("この場のライブ回収率"):
                rows_d.append(dict(label="この場のライブ成績", value=f.split("（")[0].replace("この場のライブ回収率 ", "回収率 "), rule="90%以上（50R以上の場）", ok=False))
    ex["checks"] = rows_d
    ex["info"] = list(item.get("info_flags") or [])
    if parts and kind != "noex":
        ex["score"] = dict(value=round(score, 3), thr=round(float(s2cfg["thr"]), 3),
                           parts=[p for p in sorted(parts, key=lambda p: -abs(p["eff"])) if abs(p["eff"]) >= 0.1][:3], need=need)

    # ひとことの結論（上の数字だけから）
    pa = _pct(P[axis - 1], 0)
    st, sk = item.get("state"), item.get("skip_kind")
    lcn = next((p["value"] for p in parts if p["key"] == "lcn"), None)
    if st == "bet":
        head = f"1着は{axis}号艇が本命（1着確率{pa}）。" + (f"12点で当たる見込みが{lcn}あり、レース選びの点数が基準を超えたので予想します。" if lcn else "自信度が基準を超えたので予想します。")
    elif sk == "fetchfail":
        head = "公式の直前情報を読み込めなかったため、まだ判定していません。下は展示を使わない参考予想です。"
    elif sk == "noex":
        head = "展示がまだ出ていないため、まだ判定していません。" + f"展示を使わない予想では1着は{axis}号艇（{pa}）。"
    else:
        rr = lambda r_: r_["rule"].replace("基準 ", "").replace(" ", "")
        if P[axis - 1] >= 0.55:
            lead = f"1着は{axis}号艇が有力（{pa}）ですが、"
        else:
            lead = f"1着が絞り切れず（{axis}号艇{pa}・{l2}号艇{_pct(P[l2 - 1], 0)}）、"
        bad = []
        for r_ in rows_d:
            if r_["ok"] is not False:
                continue
            if r_["label"] == "レース選びの点数":
                bad.append(f"12点で当たる見込みが{need['now']}（おすすめになる目安は約{need['need']}以上）で、レース選びの点数が基準に届きません" if need
                           else f"レース選びの点数が{r_['value']}で基準（{rr(r_)}）に届きません")
            elif r_["label"] == "自信度":
                bad.append(f"自信度が{r_['value']}で基準（{rr(r_)}）に届きません")
            elif r_["label"] == "風速":
                bad.append(f"風速が{r_['value']}で基準（{rr(r_)}）を超えています")
            else:
                bad.append(f"{r_['label']}が{r_['value']}（基準 {rr(r_)}）です")
        head = lead + ("。また、".join(bad) if bad else "見送りの条件に当たりました") + "。"
    ex["head"] = head
    return ex
