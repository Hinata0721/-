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
    ("motor", ["motor_2", "motor_2_dev", "motor_2_rank", "rt_m", "rt_m_dev"]),
    ("boat", ["boat_2", "boat_2_dev"]),
    ("exhibit", ["ex_time", "ex_rank", "ex_diff", "ex_dev"]),
    ("start", ["rc_st", "avg_st", "rc_st_dev", "rc_st_rank", "avg_st_dev", "avg_st_rank", "rcst_st_one"]),
    ("flying", ["f_rate"]),
    ("series", ["ser_n", "ser_avg", "ser_pts", "ser_pts_dev", "ser_pts_rank"]),
    ("body", ["weight", "age"]),
    ("water", ["wind", "wave"]),
    ("tide", ["tide_lvl", "tide_trend"]),
    ("rating", ["rt_s", "rt_s_dev", "rt_s_rank", "rt_s_gap", "rt_n"]),
    ("form", ["rt_f", "rt_f_dev"]),
    ("grade", ["g_sg", "g_g1", "g_g2", "g_g3", "rn_final", "rn_semi", "rn_fixed", "night"]),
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
    if col not in g.columns:
        return None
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
        rm = _rank(g, "rt_m", lane) if v("rt_m") not in (None, 0.0) else None
        t = f"モーター2連率 {m:.1f}%（6艇中{_rank(g, 'motor_2', lane)}位）" if m and m > 0 else "新モーター（2連率 0.00）"
        return t + (f"・モーターの点数 6艇中{rm}位" if rm else "")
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
    if key == "rating":
        rk = _rank(g, "rt_s", lane)
        return f"選手の強さの点数（過去の全レースの着順から計算）6艇中{rk}位" if rk else "選手の強さの点数"
    if key == "form":
        rk = _rank(g, "rt_f", lane)
        return f"最近の調子の点数（直近の着順ほど重く計算）6艇中{rk}位" if rk else "最近の調子の点数"
    if key == "grade":
        nm = [t for c, t in (("g_sg", "SG"), ("g_g1", "G1"), ("g_g2", "G2"), ("g_g3", "G3"), ("rn_final", "優勝戦"), ("rn_semi", "準優勝戦"),
                             ("rn_fixed", "進入固定"), ("night", "ナイター")) if (v(c) or 0) > 0]
        return "レースの種類（" + ("・".join(nm) if nm else "一般戦") + "）"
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


def build(item, P, C, g, contrib, feats, combos, kind, s2cfg, cfg, near_min=35, venue="", rl=None, mixx=None, kim=None):
    """1レース分の理由。item は predict.py のレース（state・flags・weather・evidence などが入った後）
    mixx：本番が混ぜた形のとき、その中の LightGBM（9本の平均）の各艇の寄与 sh・項目 fs・そのレースの行 g（強さの点数つき）と、
    2つのモデルそれぞれの1着確率 nn・gbm。これがあれば決め手はこちらから出す（本番の確率を出したモデルの中身）。
    kim：選手ごと・コースごとの過去の出走数と1着の決まり手（kimarite_stats）"""
    P = np.asarray(P, float)
    src = "old"
    if mixx and mixx.get("sh") is not None and mixx.get("g") is not None:
        contrib, feats, g = np.asarray(mixx["sh"], float), list(mixx["fs"]), mixx["g"].reset_index(drop=True)
        src = "mix"
    order = list(np.argsort(-P))
    axis, l2 = int(order[0]) + 1, int(order[1]) + 1
    rows = {int(r.lane): r for _, r in g.iterrows()}
    names = {e["lane"]: e.get("name") for e in item.get("entries", [])}
    ex = dict(model=kind, why_src=src)

    # 1着の本命：確率と、その確率を押し上げた／下げた項目
    ax = dict(lane=axis, name=names.get(axis), p=round(float(P[axis - 1]), 4), second=l2, p2=round(float(P[l2 - 1]), 4))
    if contrib is not None:
        fa = boat_factors(contrib[axis - 1], feats, rows[axis], g, venue)
        ax["plus"] = [t for k, c, t in fa if c > 0.05][:3]
        mi = [t for k, c, t in fa[::-1] if c < -0.1][:1]
        ax["minus"] = mi
    ex["axis"] = ax

    # 2着・3着の相手：上位N点の2着・3着に何回入っているか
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
            thr = float(item.get("thr_used") or cfg["thr"])   # 2026-12-22〜 実際に判定に使った線（20R版 0.73898／Trio20 が無いレースは v2.2 の線）
            rows_d.append(dict(label="自信度", value=_pct(item.get("conf"), 1), rule=f"基準 {_pct(thr, 1)} 以上", ok=(item.get("conf") or 0) >= thr))
        mw = cfg.get("max_wind")
        if mw is not None and w.get("wind") is not None:
            if item.get("engine25") in ("allin25", "no_t20"):   # 2026-12-25〜 25R線は風が強くても見送りにしない（自信度だけで判断）
                rows_d.append(dict(label="風速", value=f"{w.get('wind')}m", rule="見送りの条件にしない（自信度で判断）", ok=True))
            else:
                rows_d.append(dict(label="風速", value=f"{w.get('wind')}m", rule=f"基準 {mw}m 以下", ok=(w.get("wind") or 0) <= mw))
        for f in item.get("flags") or []:
            if f.startswith("この場のライブ回収率"):
                rows_d.append(dict(label="この場のライブ成績", value=f.split("（")[0].replace("この場のライブ回収率 ", "回収率 "), rule="見送りの条件にしない（表示だけ）" if item.get("engine56") else "90%以上（50R以上の場）", ok=bool(item.get("engine56"))))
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
        cr = next((r_ for r_ in rows_d if r_["label"] == "自信度"), None)
        head = f"1着は{axis}号艇が本命（1着確率{pa}）。" + (f"12点で当たる見込みが{lcn}あり、レース選びの点数が基準を超えたので予想します。" if lcn else
                (f"{len(combos)}点のどれかが来る確率（自信度）が{cr['value']}で、基準（{cr['rule'].replace('基準 ', '')}）を超えたので予想します。" if cr
                 else "自信度が基準を超えたので予想します。"))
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
    if mixx and mixx.get("nn") is not None and mixx.get("gbm") is not None:
        ex["models"] = dict(nn=[round(float(x), 4) for x in mixx["nn"]], gbm=[round(float(x), 4) for x in mixx["gbm"]])
        if mixx.get("base") is not None:
            ex["models"]["mix"] = [round(float(x), 4) for x in mixx["base"]]
            ex["models"]["final"] = [round(float(x), 4) for x in P]
            ex["models"]["corrected"] = bool(mixx.get("corrected"))
    try:
        ex["plan"] = plan(item, P, C, combos, cfg, kind)
    except Exception as e_:
        ex["plan_error"] = str(e_)[:120]
    try:
        ex["data"] = datatable(item, P, C, g, kim)
    except Exception as e_:
        ex["data_error"] = str(e_)[:120]
    try:
        ex["tenkai"] = tenkai(item, P, C, g, contrib, feats, combos, kind, venue, rl, kim=kim)
    except Exception as e_:
        ex["tenkai_error"] = str(e_)[:120]
    return ex


def _marg(C):
    """3連単の確率（120通り）から、各艇の1着・2着・3着の確率"""
    from itertools import permutations
    PM = np.array(list(permutations(range(6), 3)))
    C = np.asarray(C, float)
    out = np.zeros((3, 6))
    for k in range(3):
        np.add.at(out[k], PM[:, k], C)
    return out


def _perms():
    from itertools import permutations
    return np.array(list(permutations(range(6), 3)))


def cond2(C, a):
    """1着が a 号艇のときの、各艇の2着の確率（3連単の確率から）"""
    PM = _perms(); C = np.asarray(C, float)
    m = PM[:, 0] == a - 1; out = np.zeros(6)
    np.add.at(out, PM[m, 1], C[m]); t = out.sum()
    return out / t if t > 0 else out


def cond3(C, a, b):
    """1着 a・2着 b のときの、各艇の3着の確率"""
    PM = _perms(); C = np.asarray(C, float)
    m = (PM[:, 0] == a - 1) & (PM[:, 1] == b - 1); out = np.zeros(6)
    np.add.at(out, PM[m, 2], C[m]); t = out.sum()
    return out / t if t > 0 else out


KIM_ORDER = ["逃げ", "差し", "まくり", "まくり差し", "抜き", "恵まれ"]


def kimarite_stats(kr, kb, tobans):
    """選手ごと・コースごとの過去の出走数と、そのコースで1着だったときの決まり手の回数（公式の競走成績から。その日より前の全部）。
    コースは実際に入ったコース（features の rc_n と同じ数え方）。返り値 {(登録番号, コース): dict(n=出走数, w=1着数, k={決まり手: 回数})}"""
    import pandas as pd
    b = kb[kb["toban"].isin(list(tobans)) & kb["course"].notna()][["date", "jcd", "rno", "toban", "course", "finish"]]
    out = {}
    for (t, c), n in b.groupby(["toban", "course"]).size().items():
        out[(int(t), int(c))] = dict(n=int(n), w=0, k={})
    w = b[b["finish"] == 1]
    if "kimarite" in kr.columns and len(w):
        w = w.merge(kr[["date", "jcd", "rno", "kimarite"]], on=["date", "jcd", "rno"], how="left")
        for (t, c, k), n in w.groupby(["toban", "course", w["kimarite"].fillna("不明")]).size().items():
            d = out.setdefault((int(t), int(c)), dict(n=0, w=0, k={}))
            d["w"] += int(n); d["k"][str(k)] = d["k"].get(str(k), 0) + int(n)
    return out


def kim_text(kim, toban, course):
    """「5コースで過去48走・1着3回（まくり差し2・まくり1）」"""
    d = (kim or {}).get((int(toban), int(course))) if toban is not None else None
    if not d or not d["n"]:
        return f"{course}コースで走った記録なし"
    if not d["w"]:
        return f"{course}コースで過去{d['n']}走・1着なし"
    ks = sorted(d["k"].items(), key=lambda kv: (-kv[1], KIM_ORDER.index(kv[0]) if kv[0] in KIM_ORDER else 9))
    return f"{course}コースで過去{d['n']}走・1着{d['w']}回（" + "・".join(f"{k}{n}" for k, n in ks) + "）"


STAKE_TXT = {"given": "当たる確率と先に見積もった人気を比べて、どの目が来ても戻りの差が大きくなりすぎないように", "prob6fit": "確率の6乗に比例", "prob5fit": "確率の5乗に比例", "prob2": "確率の2乗に比例", "prob": "確率に比例", "inv_odds": "払戻がそろうように", "equal": "均等"}


def plan(item, P, C, combos, cfg, kind):
    """この{N}点にした理由：選び方・合計の確率と基準・1着別の内訳・本命／抑えの合計・入れなかった最上位の目・金額の付け方"""
    from itertools import permutations
    C = np.asarray(C, float); C = C / C.sum()
    PM = ["%d-%d-%d" % (a + 1, b + 1, c + 1) for a, b, c in permutations(range(6), 3)]
    pr = dict(zip(PM, C))
    n = len(combos); tot = sum(pr.get(c, 0) for c in combos)
    lines = []
    bet = item.get("state") == "bet"
    lines.append(f"モデルが出した3連単120通りの確率を高い順に並べ、上から{n}点を選んでいます（点数は毎回{n}点）。"
                 + ("確率は、2つのAIを混ぜた確率に、展示・今節の機力・スタート・進入の傾向の補正をかけたものです。" if item.get("engine13") == "mix13" else "")
                 + ("さらに別の独立したモデル（Trio20）と過去の着差の補正（Margin13）も加え、5つの予想を2025年のデータで決めた重みで合わせています。" if item.get("engine25") == "allin25"
                    else "" if item.get("engine25") == "no_t20" else
                    "さらに別の独立したモデル（Trio20）の確率と半々で混ぜています。" if item.get("engine20") == "pool20" else "")
                 + ("それに、進入→スタート→1周目の流れをこのレースだけで何千回も引いて出した確率を合わせています。" if item.get("engine56") in ("v3", "v4") else ""))
    thr = item.get("thr_used") or cfg.get("thr")
    if thr is not None:
        lines.append(f"{n}点のどれかが来る確率は合わせて{_pct(tot, 1)}（これが自信度）。" +
                     (f"おすすめにする基準{_pct(float(thr), 1)}を超えました。" if bet else
                      (f"おすすめにする基準{_pct(float(thr), 1)}に届きませんでした。" if tot < float(thr) else "")))
    byf = {}
    for c in combos:
        f = int(c[0]); x = byf.setdefault(f, [0, 0.0]); x[0] += 1; x[1] += pr.get(c, 0)
    bf = sorted(byf.items(), key=lambda kv: -kv[1][1])
    lines.append("1着別では、" + "、".join(f"{f}号艇1着が{k}点（合わせて{_pct(p_)}）" for f, (k, p_) in bf) + "。")
    t1, t2 = (cfg.get("tiers") or [3, 8])[:2]
    if n >= t2:
        lines.append(f"◎本命の{t1}点だけで{_pct(sum(pr.get(c, 0) for c in combos[:t1]))}、○抑えまでの{t2}点で{_pct(sum(pr.get(c, 0) for c in combos[:t2]))}。")
    rest = sorted(((c, p_) for c, p_ in pr.items() if c not in combos), key=lambda kv: -kv[1])
    if rest:
        lines.append(f"入れなかった目で一番確率が高いのは{rest[0][0]}（{_pct(rest[0][1], 1)}）。")
    if bet:
        st = STAKE_TXT.get(item.get("stake_mode") or cfg.get("stake"), None)
        if st:
            lines.append(f"金額は、{st}配っています（1Rの合計{int(float(cfg.get('budget', 0))):,}円・各100円以上）。" if item.get("stake_mode") == "given" else
                         f"金額は確率の高い目ほど厚くしています（{st}・1Rの合計{int(float(cfg.get('budget', 0))):,}円が目安）。")
    return dict(lines=lines, by_first=[dict(lane=f, n=k, p=round(float(p_), 4)) for f, (k, p_) in bf], total=round(float(tot), 4))


def datatable(item, P, C, g, kim=None):
    """6艇のデータ比較（予想に使っている項目の実際の値）。表示で各列の一番よい値に印を付ける"""
    M = _marg(C)
    names = {e["lane"]: e.get("name") for e in item.get("entries", [])}
    out = []
    for _, r in g.iterrows():
        l = int(r.lane); v = lambda c: _num(r.get(c))
        cls = CLS.get(int(v("cls_n") or 0), "")
        d = dict(lane=l, name=names.get(l), cls=cls, nat=v("nat_win"), loc=v("loc_win"), rcw=v("rc_win"), rc3=v("rc_top3"),
                 rcn=int(v("rc_n") or 0), mot=v("motor_2"), ex=v("ex_time"), st=v("avg_st"), p1=round(float(M[0][l - 1]), 4),
                 p3=round(float(M.sum(0)[l - 1]), 4))
        if "rt_s" in g.columns:
            d["rt"] = _rank(g, "rt_s", l); d["fm"] = _rank(g, "rt_f", l)
        out.append(d)
    return out


COURSE_HOW = {1: "逃げ", 2: "差し", 3: "まくり・まくり差し", 4: "まくり・まくり差し", 5: "まくり差し", 6: "まくり差し"}
COURSE_WIN = {1: "逃げ切る", 2: "差して1着になる", 3: "まくり・まくり差しで1着になる", 4: "まくり・まくり差しで1着になる", 5: "まくり差しで1着になる", 6: "まくり差しで1着になる"}


def tenkai(item, P, C, g, contrib, feats, combos, kind, venue, rl=None, kim=None):
    """展開予想：スタート→1マーク→2着・3着→波乱の芽 の筋書きを、実際のデータとモデルの確率だけで組み立てる。
    使うもの：展示の進入と展示ST（公式の直前情報）、平均ST・コース別ST（過去の結果から計算）、F（公式の出走表）、
    モデルの確率（3連単120通り。1着・2着・3着、1着が決まったときの2着・3着）、各艇の確率を上げた項目（寄与）、
    選手のコース別の1着と決まり手（過去の競走成績）、場の決まり手の割合（直近90日）。
    「〇コースからなら差し」などの書き方は、そのコースから1着になるときの一般的な形で、モデルが決まり手を予想しているわけではない（表示でもそう書く）。"""
    P = np.asarray(P, float)
    M = _marg(C)
    rows = {int(r.lane): r for _, r in g.iterrows()}
    names = {e["lane"]: e.get("name") for e in item.get("entries", [])}
    nm = lambda l: f"{l}号艇" + (f" {names[l]}" if names.get(l) else "")
    order = [int(i) + 1 for i in np.argsort(-P)]
    axis, l2 = order[0], order[1]
    num = lambda l, c: _num(rows[l].get(c)) if l in rows else None
    tb = lambda l: int(num(l, "toban")) if num(l, "toban") is not None else None
    facs = {}
    if contrib is not None:
        for l in range(1, 7):
            facs[l] = boat_factors(contrib[l - 1], feats, rows[l], g, venue)
    def tops(l, k=2, skip=("lane", "body", "venue", "tide", "water", "grade")):
        return [t for kk, c, t in facs.get(l, []) if c > 0.05 and kk not in skip][:k]
    def weak(l):
        return next((t for k, c, t in facs.get(l, [])[::-1] if c < -0.1 and k not in ("lane", "body", "venue", "tide", "water", "grade")), None)
    st_ = {int(k): v for k, v in (item.get("ex_st") or {}).items()}
    course = {l: (st_.get(l, {}).get("course") or l) for l in range(1, 7)}
    w = item.get("weather") or {}
    r0 = g.iloc[0]
    vtr = {k: _num(r0.get(k)) for k in ("v_nige_90", "v_sashi_90", "v_makuri_90", "v_c1_90")}
    steps = []
    bet = item.get("state") == "bet"
    strong = P[axis - 1] >= 0.55
    close = P[axis - 1] < 0.55 and P[axis - 1] - P[l2 - 1] < 0.15

    # ① 進入とスタート
    t = []
    strip = []
    fls_ = []
    if kind == "main" and len(st_) == 6 and all(v.get("course") for v in st_.values()):
        ordl = [l for l, v in sorted(st_.items(), key=lambda kv: kv[1]["course"])]
        txt = "".join(map(str, ordl[:3])) + "/" + "".join(map(str, ordl[3:]))
        moved = [l for l in ordl if st_[l]["course"] != l]
        t.append(f"展示は枠なり進入（{txt}）。" if not moved else
                 f"展示の進入は{txt}（" + "・".join(f"{l}号艇が{st_[l]['course']}コース" for l in moved) + "）。")
        ok = {l: v for l, v in st_.items() if v.get("st") is not None and not str(v.get("raw", "")).startswith("F")}
        if ok:
            mn = min(v["st"] for v in ok.values())
            fls_ = sorted(l for l in ok if ok[l]["st"] == mn)
            t.append(f"展示STは" + "・".join(f"{l}号艇" for l in fls_) + f"の{ok[fls_[0]]['raw']}が最速。")
        fls = [l for l, v in st_.items() if str(v.get("raw", "")).startswith("F")]
        if fls:
            t.append("展示でフライング：" + "・".join(f"{l}号艇" for l in sorted(fls)) + "（展示なので本番の罰則はありません）。")
        for l in ordl:
            v = st_[l]
            strip.append(dict(lane=l, course=v["course"], raw=v.get("raw") or "", fast=l in fls_,
                              f=str(v.get("raw", "")).startswith("F")))
    else:
        t.append("展示前のため、進入と展示STはまだ分かりません。" if kind != "main" else "展示の進入・展示STは取得できていません。")
    # 平均ST（過去の本番のスタート。予想の項目）：本命と、内側の艇より速い外の艇
    a = num(axis, "avg_st")
    if a is not None:
        t.append(f"{'本命' if strong else '1着確率トップの'}{axis}号艇の本番の平均STは{a:.2f}（6艇中{_rank(g, 'avg_st', axis, asc=True)}位）。")
        fast = [l for l in range(1, 7) if l != axis and num(l, "avg_st") is not None and course[l] > course[axis] and num(l, "avg_st") < a - 0.015]
        if fast:
            f1 = min(fast, key=lambda l: num(l, "avg_st"))
            t.append(f"外の{f1}号艇は平均ST{num(f1, 'avg_st'):.2f}と本命より速く、スタートで先に出られると1マークで攻められる形です。")
        elif course[axis] == 1:
            t.append("外の艇に本命より平均STの速い艇はいません。")
    fh = []
    for l in range(1, 7):
        f_ = ((rl or {}).get(l) or {}).get("F")
        if f_:
            fh.append(f"{l}号艇（F{f_}）")
    if fh:
        t.append("F持ち：" + "・".join(fh) + "。フライングの罰則が重くなるため、スタートを攻めにくい立場です。")
    if w.get("wind") is not None:
        t.append(f"水面は風{w.get('wind')}m・波{w.get('wave')}cm。")
    steps.append(dict(k="start", title="進入とスタート", text="".join(t), strip=strip))

    # ② 1マーク（1着争い）：本命がどう勝つか＝根拠、崩れるなら誰がどの形で
    t = []
    c1 = course[axis]
    how = COURSE_HOW.get(c1, "")
    ev = tops(axis, 3, skip=("body", "venue", "tide", "water", "grade"))
    if strong:
        t.append(f"{nm(axis)}が{c1}コースから{COURSE_WIN.get(c1, '1着になる')}のが本線（1着確率{_pct(P[axis - 1])}）。")
    elif not close:
        t.append(f"1着は{nm(axis)}が{_pct(P[axis - 1])}で最有力ですが、本命と言い切れるほどの確率ではありません（2番手は{l2}号艇{_pct(P[l2 - 1])}）。")
    else:
        t.append(f"1着は{axis}号艇{_pct(P[axis - 1])}と{l2}号艇{_pct(P[l2 - 1])}が競り合い、本命が絞り切れません。")
    if ev:
        t.append(f"{axis}号艇の根拠：" + "・".join(ev) + "。")
    kt = kim_text(kim, tb(axis), c1) if kim else None
    if kt and c1 != 1:
        t.append(f"{axis}号艇は{kt}。")
    wk = weak(axis)
    if wk:
        t.append(f"不安な点：{wk}。")
    if c1 == 1 and vtr["v_c1_90"] is not None and not any("1コース1着率" in e for e in ev):
        t.append(f"{venue}の1コースの1着率は直近90日で{_pct(vtr['v_c1_90'])}。")
    # 崩れるなら：1着確率で本命の次の2艇（5%以上）
    chs = [l for l in order[1:3] if P[l - 1] >= 0.05]
    for l in chs:
        cl = course[l]
        s_ = f"{'次点' if close and l == l2 else '崩れるなら'}{nm(l)}（1着確率{_pct(P[l - 1])}）。{cl}コースなので、1着を取るなら{COURSE_HOW.get(cl, '')}の形"
        kt = kim_text(kim, tb(l), cl) if kim else None
        if kt:
            s_ += f"で、{kt}"
        ev2 = tops(l, 2)
        if ev2:
            s_ += "。根拠：" + "・".join(ev2)
        t.append(s_ + "。")
    if axis != 1 and 1 in rows:
        wk1 = weak(1)
        t.append(f"1号艇の1着確率は{_pct(P[0])}にとどまります" + (f"。下げた主な項目は{wk1}。" if wk1 else "。"))
    if vtr["v_nige_90"] is not None:
        t.append(f"{venue}の直近90日の決まり手は逃げ{_pct(vtr['v_nige_90'])}・差し{_pct(vtr['v_sashi_90'])}・まくり系{_pct(vtr['v_makuri_90'])}。")
    steps.append(dict(k="turn1", title="1マーク（1着争い）", text="".join(t)))

    # ③ 2着・3着：本命が1着のときの2着、その次の3着（モデルの条件付きの確率）
    t = []
    q2 = cond2(C, axis)
    s2 = sorted((l for l in range(1, 7) if l != axis), key=lambda l: -q2[l - 1])
    a2, b2 = s2[0], s2[1]
    q3 = cond3(C, axis, a2)
    s3 = sorted((l for l in range(1, 7) if l not in (axis, a2)), key=lambda l: -q3[l - 1])
    a3 = s3[0]
    t.append(f"{axis}号艇が1着のとき、2着は" + "・".join(f"{l}号艇{_pct(q2[l - 1])}" for l in s2[:3]) + "の順。")
    for l, col, lab in ((a2, "rc_top2", "2連率"), (b2, "rc_top2", "2連率")):
        if q2[l - 1] < 0.12 and l == b2:
            continue
        rv = num(l, col)
        ev2 = tops(l, 1, skip=("lane", "body", "venue", "tide", "water", "grade", "course"))
        t.append(f"{l}号艇：{course[l]}コースの{lab}{_pct(rv)}" + (f"・{ev2[0]}" if ev2 else "") + "。")
    t.append(f"{axis}-{a2}のあと3着は" + "・".join(f"{l}号艇{_pct(q3[l - 1])}" for l in s3[:3]) + "の順" +
             (f"（{a3}号艇：{course[a3]}コースの3着内率{_pct(num(a3, 'rc_top3'))}）。" if num(a3, "rc_top3") is not None else "。"))
    if q2[a2 - 1] < 0.35:
        t.append(f"2着の最有力でも{_pct(q2[a2 - 1])}で、2着・3着は割れています。")
    steps.append(dict(k="place", title="2着・3着", text="".join(t)))

    # ④ 波乱の芽：本命が負ける確率、そのうち買い目が拾える分、買い目の外で一番の目
    t = []
    conf = item.get("conf")
    from itertools import permutations
    Cn = np.asarray(C, float); Cn = Cn / Cn.sum()
    PMs = ["%d-%d-%d" % (x + 1, y + 1, z + 1) for x, y, z in permutations(range(6), 3)]
    pr = dict(zip(PMs, Cn))
    lose = 1 - M[0][axis - 1]
    oth = [c for c in combos if not c.startswith(f"{axis}-")]
    t.append(f"{axis}号艇が1着を逃す確率は{_pct(lose)}。" +
             (f"{len(combos)}点のうち{axis}号艇以外が1着の目は{len(oth)}点で、合わせて{_pct(sum(pr[c] for c in oth))}をカバーしています。" if oth
              else f"{len(combos)}点はすべて{axis}号艇1着の目です。"))
    if conf is not None:
        out_ = sorted(((c, p_) for c, p_ in pr.items() if c not in combos), key=lambda kv: -kv[1])
        t.append(f"{len(combos)}点に入らない着順で決まる確率は{_pct(1 - conf)}" + (f"（その中で一番大きい目でも{out_[0][0]}の{_pct(out_[0][1], 1)}）。" if out_ else "。"))
        if item.get("state") == "skip" and kind == "main" and strong and q2[a2 - 1] < 0.35:
            t.append(f"1着は{axis}号艇が有力でも、2着・3着が割れていて{len(combos)}点に収まりきりません。")
    cnt = {l: 0 for l in range(1, 7)}
    for cb in combos:
        for x in cb.split("-"):
            cnt[int(x)] += 1
    top3 = M.sum(0)
    cand = [l for l in range(1, 7) if l not in (axis, a2, a3) and cnt[l] <= 2 and top3[l - 1] >= 0.2]
    if cand:
        l = max(cand, key=lambda l: top3[l - 1])
        tp = tops(l, 1)
        t.append(f"穴は{l}号艇（3着内の確率{_pct(top3[l - 1])}・{len(combos)}点では{cnt[l]}回）" + (f"：{tp[0]}。" if tp else "。"))
    steps.append(dict(k="upset", title="波乱の芽", text="".join(t)))

    # ひと言の筋書き（下の4段の要約。数字は上と同じもの）
    ch = chs[0] if chs else None
    if strong:
        lead = (f"{axis}号艇が{c1}コースから{COURSE_WIN.get(c1, '1着になる')}のが本線（{_pct(P[axis - 1])}）。{axis}号艇が1着なら2着は{a2}号艇（{_pct(q2[a2 - 1])}）"
                + (f"と{b2}号艇（{_pct(q2[b2 - 1])}）の争い" if q2[b2 - 1] >= 0.2 else "")
                + f"、3着は{a3}号艇が最有力。" + (f"崩れるなら{ch}号艇（1着{_pct(P[ch - 1])}）。" if ch else ""))
        if item.get("state") == "skip" and kind == "main" and q2[a2 - 1] < 0.35:
            lead = f"{axis}号艇の{how}が本線（{_pct(P[axis - 1])}）。ただし2着・3着が割れていて、{len(combos)}点に収まりにくい展開。"
    elif not close:
        lead = f"{axis}号艇が1着の最有力（{_pct(P[axis - 1])}）。ただし本命と言い切れず、{l2}号艇（{_pct(P[l2 - 1])}）にも1着の目がある展開。"
    else:
        lead = f"{axis}号艇（{_pct(P[axis - 1])}）と{l2}号艇（{_pct(P[l2 - 1])}）の1着争いで、本命を絞り切れない展開。"
    tbl = [dict(lane=l, name=names.get(l), p1=round(float(M[0][l - 1]), 4), p2=round(float(M[1][l - 1]), 4),
                p3=round(float(M[2][l - 1]), 4)) for l in range(1, 7)]
    # 同じ説明書き（何から計算した点数か）は最初の1回だけ残す
    for note in ("（過去の全レースの着順から計算）", "（直近の着順ほど重く計算）"):
        seen = False
        for st_ in steps:
            t_ = st_.get("text") or ""
            if note not in t_: continue
            if seen: st_["text"] = t_.replace(note, "")
            else:
                i_ = t_.index(note) + len(note)
                st_["text"] = t_[:i_] + t_[i_:].replace(note, ""); seen = True
    return dict(lead=lead, steps=steps, table=tbl, line=list(combos[:3]))
