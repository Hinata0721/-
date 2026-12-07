"""Per-start features of a racer's past races (the "race history" input). Shared by training (gpu/prep_hist.py) and the
CPU predictor (lab/labmodel.py), so both compute exactly the same numbers.

Source: work/k_boats.parquet (official race results, one row per boat per race; built by src/scripts/parse.py from the K files).
Columns used: date, jcd, rno, toban, lane, course, finish, finish_raw, st_race, ex_time.
Every value describes a race that is already over. The caller must pass only races from days BEFORE the race being predicted.

26 features per start (index: meaning):
 0-5  finish 1..6 (one-hot; only when finish_raw is "01".."06")
 6    flying start (finish_raw starts with "F")      7  late start (starts with "L")
 8    other non-finish (disqualified, retired, absent, ...)
 9-14 assigned lane 1..6 (one-hot)                    15-20 actual course 1..6 (one-hot)
 21   course != lane (moved in the start approach)
 22   start timing of that race, (st - 0.16) / 0.07 clipped to [-3, 5] (missing -> 0.16)
 23   start timing missing
 24   exhibition time minus that race's mean exhibition time, x10, clipped to [-5, 5]
 25   exhibition time rank within that race, (rank - 3.5) / 1.7
"""
import numpy as np, pandas as pd

COLS = ["date", "jcd", "rno", "toban", "lane", "course", "finish", "finish_raw", "st_race", "ex_time"]
NF = 26
EPOCH = pd.Timestamp("2000-01-01")


def start_features(k):
    """k: k_boats rows that contain ALL boats of every race included (needed for the in-race exhibition comparison).
    Returns float32 array (len(k), 26) in the row order of k."""
    key = [k.date, k.jcd, k.rno]
    ex = k.ex_time.where(k.ex_time > 0)
    ex_dev = (ex - ex.groupby(key).transform("mean")).fillna(0).clip(-0.5, 0.5) * 10
    ex_rank = ex.groupby(key).rank(method="min").fillna(3.5)
    fr = k.finish_raw.astype(str)
    fin = k.finish.where(fr.str.fullmatch(r"0[1-6]"))
    cols = [(fin == i) for i in range(1, 7)]
    cols += [fr.str.startswith("F"), fr.str.startswith("L"), fin.isna() & ~fr.str.startswith(("F", "L"))]
    cols += [(k.lane == i) for i in range(1, 7)] + [(k.course == i) for i in range(1, 7)]
    cols += [(k.course != k.lane) & k.course.notna()]
    cols += [((k.st_race.fillna(0.16) - 0.16) / 0.07).clip(-3, 5), k.st_race.isna(), ex_dev, (ex_rank - 3.5) / 1.7]
    return np.stack([np.asarray(c, dtype=np.float32) for c in cols], 1)


def day_number(dates):
    if isinstance(dates, (str, pd.Timestamp, np.datetime64)): return (pd.Timestamp(dates) - EPOCH).days
    return np.asarray((pd.DatetimeIndex(pd.to_datetime(np.asarray(dates))) - EPOCH).days, dtype=np.int64)


def history_for_day(kb, tobans, day, H=15):
    """Inputs for the races of one day.
    kb: k_boats (any period; rows on/after `day` are dropped here). tobans: (n_races, 6) racer numbers. day: the race day.
    Returns S (n,6,H,26) float32, sday (n,6,H) int64, sjcd (n,6,H) int64, ok (n,6,H) bool.
    Positions run oldest -> newest; a racer with m < H past starts fills the LAST m positions (same layout as training)."""
    day = pd.Timestamp(day)
    kb = kb[pd.to_datetime(kb.date) < day]                                  # leakage guard: only days before the race day
    want = set(int(t) for t in np.asarray(tobans).ravel())
    sub = kb[kb.toban.isin(want)].copy(); sub["date"] = pd.to_datetime(sub.date)
    sub = sub.sort_values(["toban", "date", "jcd", "rno"]).groupby("toban").tail(H)
    keys = sub[["date", "jcd", "rno"]].drop_duplicates()
    full = kb[COLS].copy(); full["date"] = pd.to_datetime(full.date)
    full = full.merge(keys, on=["date", "jcd", "rno"], how="inner").reset_index(drop=True)
    F = start_features(full)
    ixf = pd.Series(np.arange(len(full)), index=pd.MultiIndex.from_frame(full[["date", "jcd", "rno", "toban"]]))
    sub["fi"] = ixf.reindex(pd.MultiIndex.from_frame(sub[["date", "jcd", "rno", "toban"]])).values
    n = len(tobans); S = np.zeros((n, 6, H, NF), np.float32); sday = np.zeros((n, 6, H), np.int64)
    sjcd = np.zeros((n, 6, H), np.int64); ok = np.zeros((n, 6, H), bool)
    per = {t: g for t, g in sub.groupby("toban")}
    for i in range(n):
        for j in range(6):
            g = per.get(int(tobans[i][j]))
            if g is None: continue
            m = len(g); s = H - m
            S[i, j, s:] = F[g.fi.values.astype(int)]; sday[i, j, s:] = day_number(g.date); sjcd[i, j, s:] = g.jcd.values; ok[i, j, s:] = True
    assert (sday[ok] < day_number(day)).all()                                # leakage check
    return S, sday, sjcd, ok
