"""Claude13 の特徴づくり（1行＝1レースの1艇）。
使う情報はすべて「そのレースの展示が終わった時点」で分かるものだけ：
  - 当日の番組表（B）：級別・勝率・モーター/ボート2連率・今節成績など
  - 直前情報（previews）：展示タイム・展示ST・展示進入・チルト・体重調整・風・波・天候
  - 前日までの競走成績（K）：選手のコース別成績・ST・F・進入の傾向、モーターの展示の速さ、場のコース別の勝ちやすさ
当日の他レースの結果・オッズは使わない。
出力：$C13_DATA/feat.parquet（艇）・$C13_DATA/race.parquet（レース）"""
import os, re
import numpy as np, pandas as pd

D = os.environ["C13_DATA"]
PTS = np.array([0, 10, 8, 6, 4, 2, 1], dtype=float)  # 着順→得点（0は着外・事故）
KEY = ["date", "jcd", "rno"]


def load():
    kb = pd.read_parquet(f"{D}/k_boats.parquet"); kr = pd.read_parquet(f"{D}/k_races.parquet")
    bb = pd.read_parquet(f"{D}/b_boats.parquet"); br = pd.read_parquet(f"{D}/b_races.parquet")
    pr = pd.read_parquet(f"{D}/pv_races.parquet"); pb = pd.read_parquet(f"{D}/pv_boats.parquet")
    for t in (kb, kr, bb, br, pr, pb):
        t["date"] = pd.to_datetime(t["date"])
    pr = pr[pr.date >= "2022-01-01"]; pb = pb[pb.date >= "2022-01-01"]
    return kb, kr, bb, br, pr, pb


# ---------- 前日までの累積（窓つき） ----------
def cum_table(df, keys, vals):
    g = df.groupby(keys + ["date"], sort=True)[vals].sum().reset_index()
    g = g.sort_values(keys + ["date"])
    g[vals] = g.groupby(keys)[vals].cumsum()
    return g.sort_values("date").reset_index(drop=True)


def asof(left, cum, keys, vals, shift_days=0, prefix=""):
    """left の各行（keys, date）について、date - shift_days より前の日までの累積値"""
    l = left[keys + ["date"]].copy()
    l["_i"] = np.arange(len(l))
    l["_d"] = l["date"] - pd.Timedelta(days=shift_days)
    l = l.sort_values("_d")
    r = cum.rename(columns={"date": "_d"})
    for k in keys:  # merge_asof の by は型がそろっている必要がある
        l[k] = l[k].astype("int64"); r[k] = r[k].astype("int64")
    m = pd.merge_asof(l, r, on="_d", by=keys, allow_exact_matches=False)
    m = m.sort_values("_i")
    out = m[vals].fillna(0.0).to_numpy()
    return pd.DataFrame(out, columns=[prefix + v for v in vals], index=left.index)


def window(left, cum, keys, vals, days, prefix):
    a = asof(left, cum, keys, vals, 0)
    if days is None:
        a.columns = [prefix + v for v in vals]; return a
    b = asof(left, cum, keys, vals, days)
    w = pd.DataFrame(a.to_numpy() - b.to_numpy(), columns=[prefix + v for v in vals], index=left.index)
    return w


# ---------- 今節成績の文字列 ----------
def series_feats(s):
    s = (s or "")
    fin = [int(c) for c in s if c in "123456"]
    acc = sum(1 for c in s if c in "SFLK")
    n = len(fin) + acc
    if n == 0:
        return (0, np.nan, np.nan, np.nan, np.nan)
    pts = [PTS[f] for f in fin] + [0.0] * acc
    last = None
    for c in reversed(s.strip()):
        if c in "123456": last = int(c); break
        if c in "SFLK": last = 7; break
    return (n, float(np.mean(fin)) if fin else 6.5, float(np.mean(pts)), sum(f == 1 for f in fin) / n, last)


def race_name_cat(s):
    s = s or ""
    for k, v in (("優勝", 6), ("準優", 5), ("準々", 4), ("選抜", 3), ("特選", 3), ("特賞", 3), ("ドリーム", 3), ("予選", 1), ("一般", 0)):
        if k in s: return v
    return 2


def title_flags(t):
    t = t or ""
    lady = int(any(k in t for k in ("レディース", "ヴィーナス", "女子", "オールレディ", "クイーン", "QUEEN", "レディ")))
    rookie = int(any(k in t for k in ("ルーキー", "新鋭", "ヤング")))
    master = int(any(k in t for k in ("マスターズ", "名人")))
    m = re.search(r"第\s*(\d)日", t)
    day = int(m.group(1)) if m else 0
    return lady, rookie, master, day


def build():
    kb, kr, bb, br, pr, pb = load()
    # ---- K：1艇ごとの結果（履歴用）
    kb = kb.copy()
    fr = kb.finish_raw.astype(str)
    kb["fin"] = kb.finish.fillna(0).astype(int).clip(0, 6)
    kb["pts"] = PTS[kb.fin.values]
    kb["win"] = (kb.fin == 1).astype(float); kb["t2"] = kb.fin.between(1, 2).astype(float); kb["t3"] = kb.fin.between(1, 3).astype(float)
    kb["isF"] = fr.str.startswith("F").astype(float); kb["isL"] = fr.str.startswith("L").astype(float)
    kb["isS"] = fr.str.startswith("S").astype(float)
    kb["n"] = (~fr.str.startswith("K")).astype(float)  # 欠場以外＝出走
    st = kb.st_race.where((kb.st_race >= 0) & (kb.st_race < 1) & (kb.isF == 0))
    kb["st_n"] = st.notna().astype(float); kb["st_s"] = st.fillna(0); kb["st_q"] = (st ** 2).fillna(0)
    kb["course"] = kb.course.fillna(kb.lane).astype(int)
    kb["inner"] = ((kb.course < kb.lane) & (kb.n > 0)).astype(float)   # 枠より内に入った（前付け）
    kb["outer"] = ((kb.course > kb.lane) & (kb.n > 0)).astype(float)
    ex = kb.ex_time.where(kb.ex_time > 0)
    kb["ex_dev"] = ex - ex.groupby([kb.date, kb.jcd, kb.rno]).transform("mean")
    kb["ex_n"] = kb.ex_dev.notna().astype(float); kb["ex_s"] = kb.ex_dev.fillna(0)
    # 決まり手（勝った艇の勝ち方）
    kr2 = kr[KEY + ["kimarite"]].copy()
    kb = kb.merge(kr2, on=KEY, how="left")
    km = kb.kimarite.fillna("")
    kb["w_nige"] = ((kb.win > 0) & km.str.contains("逃")).astype(float)
    kb["w_sashi"] = ((kb.win > 0) & km.str.contains("差")).astype(float)
    kb["w_makuri"] = ((kb.win > 0) & km.str.contains("まく")).astype(float)
    kb = kb[kb.n > 0]

    # ---- 番組表（予想の土台）
    df = bb.copy()
    cnt = df.groupby(KEY).lane.transform("count")
    df = df[cnt == 6]
    df = df.merge(pb, on=KEY + ["lane"], how="left").merge(pr, on=KEY, how="left").merge(br, on=KEY, how="left")
    # 展示進入：6艇で1〜6がそろうときだけ使う。だめなら枠番
    xc = df.x_course
    ok = xc.notna().groupby([df.date, df.jcd, df.rno]).transform("all")
    perm = df.assign(_c=xc.fillna(0)).groupby(KEY)._c.transform(lambda s: set(s.astype(int)) == {1, 2, 3, 4, 5, 6})
    df["c"] = np.where(ok & perm, xc.fillna(df.lane), df.lane).astype(int)
    df["c_moved"] = (df.c != df.lane).astype(int)
    df["c_inner"] = (df.c < df.lane).astype(int)
    df = df.sort_values(KEY + ["lane"]).reset_index(drop=True)

    # ---- 選手の履歴
    V = ["n", "win", "t2", "t3", "pts", "st_n", "st_s", "st_q", "isF", "isL", "isS", "inner", "outer", "ex_n", "ex_s", "w_nige", "w_sashi", "w_makuri"]
    cr = cum_table(kb, ["toban"], V)
    for days, p in ((365, "r365_"), (90, "r90_"), (30, "r30_")):
        w = window(df, cr, ["toban"], V, days, p)
        df = pd.concat([df, w], axis=1)
    # コース別（展示進入で入るコース c）
    VC = ["n", "win", "t2", "t3", "pts", "st_n", "st_s", "w_nige", "w_sashi", "w_makuri"]
    cc = cum_table(kb, ["toban", "course"], VC)
    l = df[["toban", "c", "date"]].rename(columns={"c": "course"})
    for days, p in ((730, "rc_"), (180, "rc180_")):
        w = window(l, cc, ["toban", "course"], VC, days, p)
        df = pd.concat([df, w.set_index(df.index)], axis=1)
    # 当地（選手×場）
    cv = cum_table(kb, ["toban", "jcd"], ["n", "win", "t2", "pts"])
    w = window(df, cv, ["toban", "jcd"], ["n", "win", "t2", "pts"], 730, "rv_")
    df = pd.concat([df, w], axis=1)
    # 場×コースの勝ちやすさ（365日）
    vc = cum_table(kb, ["jcd", "course"], ["n", "win", "t2", "t3", "w_nige", "w_sashi", "w_makuri"])
    l = df[["jcd", "c", "date"]].rename(columns={"c": "course"})
    w = window(l, vc, ["jcd", "course"], ["n", "win", "t2", "t3", "w_nige", "w_sashi", "w_makuri"], 365, "vc_")
    df = pd.concat([df, w.set_index(df.index)], axis=1)
    # モーター（場×番号）の展示の速さ・成績（直近60日。交換直後は少ない）
    kbm = kb.dropna(subset=["motor_no"]).copy(); kbm["motor"] = kbm.motor_no.astype(int)
    cm = cum_table(kbm, ["jcd", "motor"], ["n", "pts", "t2", "ex_n", "ex_s"])
    w = window(df, cm, ["jcd", "motor"], ["n", "pts", "t2", "ex_n", "ex_s"], 60, "m60_")
    df = pd.concat([df, w], axis=1)

    # ---- まとめた値（平滑化した率）
    def rate(num, den, prior, k):
        return (num + prior * k) / (den + k)
    C1 = {1: .55, 2: .14, 3: .12, 4: .10, 5: .06, 6: .03}
    C2 = {1: .72, 2: .40, 3: .34, 4: .28, 5: .18, 6: .10}
    C3 = {1: .82, 2: .60, 3: .55, 4: .48, 5: .35, 6: .22}
    p1 = df.c.map(C1); p2 = df.c.map(C2); p3 = df.c.map(C3)
    X = pd.DataFrame(index=df.index)
    X["rc_win"] = rate(df.rc_win, df.rc_n, p1, 6); X["rc_t2"] = rate(df.rc_t2, df.rc_n, p2, 6); X["rc_t3"] = rate(df.rc_t3, df.rc_n, p3, 6)
    X["rc_n"] = df.rc_n; X["rc_pts"] = rate(df.rc_pts, df.rc_n, 5.2, 6)
    X["rc_st"] = rate(df.rc_st_s, df.rc_st_n, 0.165, 4)
    X["rc180_win"] = rate(df.rc180_win, df.rc180_n, p1, 4); X["rc180_t3"] = rate(df.rc180_t3, df.rc180_n, p3, 4); X["rc180_n"] = df.rc180_n
    X["rc_nige"] = rate(df.rc_w_nige, df.rc_n, 0, 8); X["rc_sashi"] = rate(df.rc_w_sashi, df.rc_n, 0, 8); X["rc_makuri"] = rate(df.rc_w_makuri, df.rc_n, 0, 8)
    for p in ("r365_", "r90_", "r30_"):
        n = df[p + "n"]
        X[p + "n"] = n
        X[p + "pts"] = rate(df[p + "pts"], n, 4.8, 5)
        X[p + "win"] = rate(df[p + "win"], n, 0.16, 5)
        X[p + "t3"] = rate(df[p + "t3"], n, 0.5, 5)
    X["st_mean"] = rate(df.r365_st_s, df.r365_st_n, 0.165, 4)
    X["st_sd"] = np.sqrt(np.maximum(rate(df.r365_st_q, df.r365_st_n, 0.165 ** 2 + 0.05 ** 2, 4) - X.st_mean ** 2, 1e-6))
    X["st90"] = rate(df.r90_st_s, df.r90_st_n, 0.165, 4)
    X["f365"] = df.r365_isF; X["f90"] = df.r90_isF; X["l365"] = df.r365_isL; X["s365"] = df.r365_isS
    X["inner_rate"] = rate(df.r365_inner, df.r365_n, 0.03, 10); X["outer_rate"] = rate(df.r365_outer, df.r365_n, 0.03, 10)
    X["ex_skill"] = rate(df.r90_ex_s, df.r90_ex_n, 0.0, 5)
    X["rv_n"] = df.rv_n; X["rv_pts"] = rate(df.rv_pts, df.rv_n, 4.8, 5)
    X["vc_win"] = rate(df.vc_win, df.vc_n, p1, 50); X["vc_t2"] = rate(df.vc_t2, df.vc_n, p2, 50); X["vc_t3"] = rate(df.vc_t3, df.vc_n, p3, 50)
    X["vc_nige"] = rate(df.vc_w_nige, df.vc_n, 0, 50); X["vc_makuri"] = rate(df.vc_w_makuri, df.vc_n, 0, 50); X["vc_sashi"] = rate(df.vc_w_sashi, df.vc_n, 0, 50)
    X["m60_n"] = df.m60_n; X["m60_pts"] = rate(df.m60_pts, df.m60_n, 4.8, 8); X["m60_ex"] = rate(df.m60_ex_s, df.m60_ex_n, 0.0, 5)
    # 番組表
    X["cls"] = df.cls.map({"A1": 4, "A2": 3, "B1": 2, "B2": 1}).fillna(1)
    for c in ("nat_win", "nat_2", "loc_win", "loc_2", "motor_2", "boat_2", "age", "weight"):
        X[c] = df[c].astype(float)
    X.loc[X.motor_2 <= 0, "motor_2"] = np.nan; X.loc[X.boat_2 <= 0, "boat_2"] = np.nan
    X.loc[X.loc_win <= 0, "loc_win"] = np.nan
    sf = np.array([series_feats(s) for s in df.series.fillna("")], dtype=float)
    X["ser_n"], X["ser_fin"], X["ser_pts"], X["ser_win"], X["ser_last"] = sf.T
    # 直前情報
    X["x_time"] = df.x_time.where(df.x_time > 0)
    X["x_st"] = df.x_st; X["x_tilt"] = df.x_tilt; X["x_wadj"] = df.x_wadj
    X["x_weight"] = df.x_weight.where(df.x_weight > 0)
    X["lane"] = df.lane; X["c"] = df.c; X["c_moved"] = df.c_moved; X["c_inner"] = df.c_inner
    # ---- レース内の相対値
    g = [df.date, df.jcd, df.rno]
    for c in ("rc_win", "rc_t3", "r365_pts", "r90_pts", "nat_win", "motor_2", "x_time", "x_st", "st_mean", "rc_st", "cls", "ser_pts", "m60_ex", "ex_skill", "rv_pts", "loc_win", "boat_2"):
        s = X[c]
        X[c + "_dev"] = s - s.groupby(g).transform("mean")
        asc = c in ("x_time", "x_st", "st_mean", "rc_st", "m60_ex", "ex_skill")
        X[c + "_rk"] = s.groupby(g).rank(ascending=asc, method="average")
    X["x_time_adj"] = X.x_time_dev - X.ex_skill  # いつもの展示の速さとの差（当日の調子・モーター）
    # 内側・外側の隣（展示進入のコース順）と1コースの艇
    order = df[["date", "jcd", "rno", "c"]].copy(); order["i"] = np.arange(len(df))
    rid = df.groupby(KEY, sort=False).ngroup().to_numpy()
    nb = ["rc_win", "rc_t3", "x_st", "st_mean", "x_time_dev", "r365_pts", "rc_makuri", "rc_sashi"]
    A = np.full((rid.max() + 1, 7, len(nb)), np.nan)
    A[rid, df.c.to_numpy(), :] = X[nb].to_numpy()
    cv = df.c.to_numpy()
    for j, nm in enumerate(nb):
        X["in_" + nm] = np.where(cv > 1, A[rid, np.maximum(cv - 1, 0), j], np.nan)
        X["out_" + nm] = np.where(cv < 6, A[rid, np.minimum(cv + 1, 6), j], np.nan)
        X["c1_" + nm] = A[rid, 1, j]
    # 自分より内の艇の中で一番速い展示ST・一番強い艇
    for nm in ("x_st", "rc_win"):
        j = nb.index(nm)
        M = A[:, 1:, j]  # コース1..6
        res = np.full(len(df), np.nan)
        for c in range(2, 7):
            sel = cv == c
            if nm == "x_st": res[sel] = np.nanmin(M[rid[sel], : c - 1], axis=1)
            else: res[sel] = np.nanmax(M[rid[sel], : c - 1], axis=1)
        X["innermost_" + nm] = res
    X["st_gap_in"] = X.x_st - X.in_x_st  # 内の艇との展示STの差（マイナスなら自分が早い）
    # ---- レースの情報
    R = df[KEY].copy()
    R["wind"] = df.pv_wind; R["wdir"] = df.pv_wdir; R["wave"] = df.pv_wave; R["weather"] = df.pv_weather
    R["air"] = df.pv_air; R["water"] = df.pv_water
    wd = df.pv_wdir.fillna(17)
    R["tail"] = np.where(wd.between(3, 7), 1, np.where(wd.between(11, 15), -1, 0)) * df.pv_wind.fillna(0)
    R["cross"] = np.where(wd.isin([1, 2, 8, 9, 10, 16]), 1, 0) * df.pv_wind.fillna(0)
    R["rno_"] = df.rno; R["rcat"] = df.b_race_name.map(race_name_cat)
    tf = np.array([title_flags(t) for t in df.title.fillna("")])
    R["lady"], R["rookie"], R["master"], R["mday"] = tf.T
    R["hour"] = pd.to_numeric(df.deadline.str.slice(0, 2), errors="coerce")
    R["month"] = df.date.dt.month
    R["ncls_a1"] = (X.cls == 4).groupby(g).transform("sum")
    X = pd.concat([df[KEY + ["lane", "toban"]], X.drop(columns=["lane"]), R.drop(columns=KEY)], axis=1)
    # ---- 結果（ラベル）と払戻
    lab = kr[KEY + ["tri", "tri_pay", "tri_pop", "wind"]].rename(columns={"wind": "k_wind"})
    kb0 = pd.read_parquet(f"{D}/k_boats.parquet", columns=KEY + ["lane", "finish", "finish_raw"]); kb0["date"] = pd.to_datetime(kb0.date)
    X = X.merge(kb0, on=KEY + ["lane"], how="left")
    race = X[KEY].drop_duplicates().merge(lab, on=KEY, how="left")
    X = X.sort_values(KEY + ["lane"]).reset_index(drop=True)
    race = race.sort_values(KEY).reset_index(drop=True)
    X.to_parquet(f"{D}/feat.parquet"); race.to_parquet(f"{D}/race.parquet")
    print(X.shape, race.shape)


if __name__ == "__main__":
    build()
