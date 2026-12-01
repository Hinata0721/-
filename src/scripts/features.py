import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""Build per-boat feature table using only information available before the race.

Pre-race sources:
  - B (番組表): class, national/local rates, motor/boat 2連率, weight, age  (published before race day)
  - K (競走成績) 展示タイム: published ~20 min before the race on 直前情報
  - K weather/wind/wave: recorded at race time (直前情報 shows near-identical values; flagged as approximation)
Rolling stats (racer course record, venue course win rate) use only races on EARLIER dates.
Actual race 進入/ST are NOT used as features (they are post-race).
"""
import numpy as np, pandas as pd

W = ROOT + "/work"

def load():
    kr = pd.read_parquet(f"{W}/k_races.parquet")
    kb = pd.read_parquet(f"{W}/k_boats.parquet")
    br = pd.read_parquet(f"{W}/b_races.parquet")
    bb = pd.read_parquet(f"{W}/b_boats.parquet")
    for d in (kr, kb, br, bb):
        d["date"] = pd.to_datetime(d["date"])
    return kr, kb, br, bb

def rolling_prior(kb, keys, value_cols, prefix):
    """Cumulative counts per key from strictly earlier dates."""
    daily = kb.groupby(keys + ["date"])[value_cols].sum().reset_index()
    cnt = kb.groupby(keys + ["date"]).size().rename("n").reset_index()
    daily = daily.merge(cnt, on=keys + ["date"])
    daily = daily.sort_values(keys + ["date"])
    g = daily.groupby(keys)
    out = daily[keys + ["date"]].copy()
    for c in value_cols + ["n"]:
        out[f"{prefix}_{c}"] = g[c].cumsum()  # inclusive; joined with allow_exact_matches=False
    return out

def venue_features(kr, kb, bb):
    """場の特性（すべてその日より前の結果から）: 直近90日と今節の1コース1着率、決まり手の割合、平均払戻と万舟率、
    同じ月の平均風速（過去の年）、新モーター期間（番組表でモーター2連率0.00の艇の割合）、水質・干満差（公式の場データ）."""
    import json as _json, os as _os
    kr = kr.copy(); kr["date"] = pd.to_datetime(kr["date"])
    w1 = kb[(pd.to_numeric(kb["finish"], errors="coerce") == 1)][["date", "jcd", "rno", "course"]].copy()
    w1["date"] = pd.to_datetime(w1["date"])
    r = kr.merge(w1, on=["date", "jcd", "rno"], how="left")
    r["c1win"] = (pd.to_numeric(r["course"], errors="coerce") == 1).astype(float)
    r["nige"] = (r["kimarite"] == "逃げ").astype(float) if "kimarite" in r else np.nan
    r["sashi"] = r["kimarite"].isin(["差し"]).astype(float) if "kimarite" in r else np.nan
    r["makuri"] = r["kimarite"].isin(["まくり", "まくり差し"]).astype(float) if "kimarite" in r else np.nan
    r["pay"] = pd.to_numeric(r["tri_pay"], errors="coerce")
    r["man"] = (r["pay"] >= 10000).astype(float)
    r["one"] = 1.0
    d = r.groupby(["jcd", "date"])[["c1win", "nige", "sashi", "makuri", "pay", "man", "one"]].sum().reset_index().sort_values(["jcd", "date"])
    out = []
    for j, g in d.groupby("jcd"):
        g = g.set_index("date").asfreq("D").fillna(0)
        roll = g.rolling("90D").sum().shift(1)  # strictly earlier days
        # series: runs of consecutive racing days
        racing = g["one"] > 0
        sid = (racing & ~racing.shift(1, fill_value=False)).cumsum()
        ser = g[["c1win", "one"]].groupby(sid).cumsum().shift(1).where(sid.eq(sid.shift(1)), 0)
        o = pd.DataFrame(index=g.index)
        o["v_c1_90"] = (roll["c1win"] + 25) / (roll["one"] + 50)
        o["v_nige_90"] = (roll["nige"] + 25) / (roll["one"] + 50)
        o["v_sashi_90"] = (roll["sashi"] + 7) / (roll["one"] + 50)
        o["v_makuri_90"] = (roll["makuri"] + 9) / (roll["one"] + 50)
        o["v_pay_90"] = (roll["pay"] + 50 * 3000) / (roll["one"] + 50)
        o["v_man_90"] = (roll["man"] + 50 * 0.08) / (roll["one"] + 50)
        o["v_c1_series"] = (ser["c1win"] + 5) / (ser["one"] + 10)
        o["jcd"] = j
        out.append(o.reset_index())
    vf = pd.concat(out)
    # 同じ月の平均風速（その年より前）
    kr["month"] = kr["date"].dt.month; kr["year"] = kr["date"].dt.year
    mw = kr.groupby(["jcd", "year", "month"])["wind"].agg(["sum", "count"]).reset_index()
    mw = mw.sort_values("year")
    mw["cs"] = mw.groupby(["jcd", "month"])["sum"].cumsum() - mw["sum"]
    mw["cn"] = mw.groupby(["jcd", "month"])["count"].cumsum() - mw["count"]
    mw["v_wind_month"] = np.where(mw["cn"] > 0, mw["cs"] / mw["cn"].replace(0, np.nan), np.nan)
    # 新モーター期間: その日の番組表でモーター2連率0.00の艇の割合
    b = bb.copy(); b["date"] = pd.to_datetime(b["date"])
    nm = b.assign(z=(b["motor_2"] <= 0).astype(float)).groupby(["jcd", "date"])["z"].mean().rename("v_newmotor").reset_index()
    st = _json.load(open(f"{W}/venue_static.json")) if _os.path.exists(f"{W}/venue_static.json") else {}
    stat = pd.DataFrame([dict(jcd=int(k), v_water={"淡水": 0, "汽水": 1, "海水": 2}.get(v["water"]), v_tidal=1 if v["tide"] == "あり" else 0)
                         for k, v in st.items()]) if st else pd.DataFrame(columns=["jcd", "v_water", "v_tidal"])
    return vf, mw[["jcd", "year", "month", "v_wind_month"]], nm, stat

def build(frames=None):
    kr, kb, br, bb = frames if frames is not None else load()
    kb = kb.copy()
    for c in ("st_race", "course", "finish", "ex_time"):
        kb[c] = pd.to_numeric(kb[c], errors="coerce")
    kb["w1"] = (kb["finish"] == 1).astype(int)
    kb["w2"] = (kb["finish"] <= 2).astype(int)
    kb["w3"] = (kb["finish"] <= 3).astype(int)
    hist = kb.dropna(subset=["course"]).copy()
    hist["course"] = hist["course"].astype(int)

    # racer x course record (by actual course in past races)
    rc = rolling_prior(hist, ["toban", "course"], ["w1", "w2", "w3"], "rc")
    # racer x course: average race ST (strictly earlier dates)
    hs = hist.dropna(subset=["st_race"]).copy()
    hs["st_ok"] = hs["st_race"].clip(lower=0, upper=1)
    hs["st_one"] = 1
    rcst = rolling_prior(hs, ["toban", "course"], ["st_ok", "st_one"], "rcst")
    # racer overall: starts, flying count, average ST (strictly earlier dates)
    kb2 = kb.copy()
    kb2["is_f"] = (kb2["finish_raw"].astype(str).str.startswith("F")).astype(int)
    kb2["st_ok"] = kb2["st_race"].clip(lower=0, upper=1).fillna(0)
    kb2["st_one"] = kb2["st_race"].notna().astype(int)
    rr = rolling_prior(kb2, ["toban"], ["is_f", "st_ok", "st_one"], "rr")
    # venue x course win rate
    vc = rolling_prior(hist, ["jcd", "course"], ["w1"], "vc")

    df = bb.merge(kb[["date", "jcd", "rno", "lane", "toban", "finish", "finish_raw", "ex_time", "course", "st_race"]],
                  on=["date", "jcd", "rno", "lane", "toban"], how="inner")
    df["date"] = pd.to_datetime(df["date"])
    df = df.merge(kr[["date", "jcd", "rno", "wind", "wave", "wind_dir", "weather", "tri", "tri_pay", "tri_pop",
                      "trio", "trio_pay", "exa", "exa_pay", "race_name"]], on=["date", "jcd", "rno"], how="left")
    df = df.merge(br[["date", "jcd", "rno", "deadline", "title"]], on=["date", "jcd", "rno"], how="left")

    # assume course == lane (枠なり) for pre-race lookups; 展示進入 checked later for candidates
    df["exp_course"] = df["lane"]
    df = df.sort_values("date")
    rc2 = rc.rename(columns={"course": "exp_course"}).sort_values("date")
    df = pd.merge_asof(df, rc2, on="date", by=["toban", "exp_course"], direction="backward", allow_exact_matches=False)
    vc2 = vc.rename(columns={"course": "exp_course"}).sort_values("date")
    df = pd.merge_asof(df, vc2, on="date", by=["jcd", "exp_course"], direction="backward", allow_exact_matches=False)
    rcst2 = rcst.rename(columns={"course": "exp_course"}).sort_values("date")
    df = pd.merge_asof(df, rcst2, on="date", by=["toban", "exp_course"], direction="backward", allow_exact_matches=False)
    df = pd.merge_asof(df, rr.sort_values("date"), on="date", by="toban", direction="backward", allow_exact_matches=False)
    for c in ["rcst_st_ok", "rcst_st_one", "rcst_n", "rr_is_f", "rr_st_ok", "rr_st_one", "rr_n"]:
        df[c] = df[c].fillna(0)
    df["rc_st"] = (df["rcst_st_ok"] + 3 * 0.17) / (df["rcst_st_one"] + 3)
    df["avg_st"] = (df["rr_st_ok"] + 3 * 0.17) / (df["rr_st_one"] + 3)
    df["f_rate"] = df["rr_is_f"] / (df["rr_n"] + 20)
    # this-series results from 番組表 (今節成績): finishes as digits; others (F/L/K/S/blank) ignored
    def series_stats(sr):
        d = [int(ch) for ch in str(sr) if ch in "123456"]
        pts = {1: 10, 2: 8, 3: 6, 4: 4, 5: 2, 6: 1}
        return (len(d), (sum(d) / len(d)) if d else 3.5, (sum(pts[x] for x in d) / len(d)) if d else 5.0)
    ss = df["series"].map(series_stats)
    df["ser_n"] = ss.map(lambda t: t[0]); df["ser_avg"] = ss.map(lambda t: t[1]); df["ser_pts"] = ss.map(lambda t: t[2])
    for c in ["rc_w1", "rc_w2", "rc_w3", "rc_n", "vc_w1", "vc_n"]:
        df[c] = df[c].fillna(0)
    # smoothed rates
    prior1 = {1: .5, 2: .14, 3: .12, 4: .1, 5: .06, 6: .03}
    df["rc_win"] = (df["rc_w1"] + 5 * df["exp_course"].map(prior1)) / (df["rc_n"] + 5)
    df["rc_top2"] = (df["rc_w2"] + 5 * 2 * df["exp_course"].map(prior1)) / (df["rc_n"] + 5)
    df["rc_top3"] = (df["rc_w3"] + 5 * 0.5) / (df["rc_n"] + 5)
    df["vc_win"] = (df["vc_w1"] + 50 * df["exp_course"].map(prior1)) / (df["vc_n"] + 50)

    cls_map = {"A1": 4, "A2": 3, "B1": 2, "B2": 1}
    df["cls_n"] = df["cls"].map(cls_map)
    key = ["date", "jcd", "rno"]
    g = df.groupby(key)
    df["nboats"] = g["lane"].transform("size")
    df["ex_rank"] = g["ex_time"].rank(method="min")
    df["ex_diff"] = df["ex_time"] - g["ex_time"].transform("min")
    df["ex_dev"] = df["ex_time"] - g["ex_time"].transform("mean")
    for c in ["nat_win", "loc_win", "motor_2", "boat_2", "cls_n", "rc_win", "nat_2", "rc_st", "avg_st", "ser_pts"]:
        df[f"{c}_dev"] = df[c] - g[c].transform("mean")
        df[f"{c}_rank"] = g[c].rank(ascending=False, method="min")
        # gap to best of the other boats
        mx = g[c].transform("max")
        tmp = df[key + [c]].sort_values(c, ascending=False)
        sec = tmp.groupby(key)[c].nth(1)
        sec = tmp.loc[sec.index, key + [c]].rename(columns={c: "_sec"})
        second = df[key].merge(sec, on=key, how="left")["_sec"].values
        second = np.where(np.isnan(second), mx, second)
        df[f"{c}_gap"] = np.where(df[c] >= mx, df[c] - second, df[c] - mx)
    try:
        vf, mw, nm, stat = venue_features(kr, kb, bb)
        df = df.merge(vf, on=["jcd", "date"], how="left")
        df["month"] = df["date"].dt.month; df["year_"] = df["date"].dt.year
        df = df.merge(mw.rename(columns={"year": "year_"}), on=["jcd", "year_", "month"], how="left")
        df = df.merge(nm, on=["jcd", "date"], how="left")
        df = df.merge(stat, on="jcd", how="left")
    except Exception as e:
        print("venue features skipped:", e)
    # 気象庁の潮位表（ボートレース公式以外）: 締切予定時刻の潮位（その日の平均との差）と1時間の変化
    try:
        import tide as _tide
        tt = _tide.load()
        key2 = df[["jcd", "date", "deadline"]].drop_duplicates()
        vals = [_tide.tide_at(tt, j, d, dl) if isinstance(dl, str) else (None, None) for j, d, dl in key2.itertuples(index=False)]
        key2["tide_lvl"] = [v[0] for v in vals]; key2["tide_trend"] = [v[1] for v in vals]
        df = df.merge(key2, on=["jcd", "date", "deadline"], how="left")
    except Exception as e:
        print("tide skipped:", e)
        df["tide_lvl"] = np.nan; df["tide_trend"] = np.nan
    df["head_wind"] = 0
    df["year"] = df["date"].dt.year
    return df

FEATS = ["lane", "jcd", "cls_n", "nat_win", "nat_2", "loc_win", "loc_2", "motor_2", "boat_2", "weight", "age",
         "ex_time", "ex_rank", "ex_diff", "ex_dev", "rc_win", "rc_top2", "rc_top3", "rc_n", "vc_win",
         "wind", "wave",
         "nat_win_dev", "nat_win_rank", "nat_win_gap", "loc_win_dev", "motor_2_dev", "motor_2_rank", "boat_2_dev",
         "cls_n_dev", "rc_win_dev", "rc_win_rank", "rc_win_gap", "nat_2_dev", "nat_2_gap"]
FEATS_V3 = None  # set below
FEATS_V2 = FEATS + ["rc_st", "avg_st", "f_rate", "ser_n", "ser_avg", "ser_pts",
                    "rc_st_dev", "rc_st_rank", "avg_st_dev", "avg_st_rank", "ser_pts_dev", "ser_pts_rank", "rcst_st_one"]

if __name__ == "__main__":
    df = build()
    df.to_parquet(f"{W}/features.parquet")
    print(df.shape, df["date"].min(), df["date"].max())
    print(df[FEATS].describe().T[["mean", "min", "max"]])

VENUE_FEATS = ["v_c1_90", "v_nige_90", "v_sashi_90", "v_makuri_90", "v_pay_90", "v_man_90", "v_c1_series",
               "v_wind_month", "v_newmotor", "v_water", "v_tidal"]
FEATS_V3 = FEATS_V2 + VENUE_FEATS                      # 場の特性（公式データから計算）
FEATS_V4 = FEATS_V3 + ["tide_lvl", "tide_trend"]       # ＋気象庁の潮位（公式以外）
