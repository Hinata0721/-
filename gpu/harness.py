"""Common scoring for GPU model experiments (lab only; production code is not touched).

Every model is scored the same way on the same held-out period:
  - 13 tickets per race = the 13 most likely of the 120 trifecta orders; confidence = their total probability
  - races skipped when data is missing or wind >= 5 m (the filters that can be checked from local data)
  - confidence threshold chosen on the validation period (2025-07..12) to give a target number of races per day,
    then applied unchanged to the test period (2026-01-01..2026-11-30) = honest out-of-sample numbers
  - return with equal stakes (100 yen per ticket, uses the official trifecta payout), and, where production's backtest
    has final odds for that race, also with production's odds-based stakes
"""
import itertools, os
import numpy as np, pandas as pd

ROOT = os.environ.get("YOSO_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = os.path.join(ROOT, "work")
PERMS = np.array(list(itertools.permutations(range(6), 3)))
PERM_STR = np.array([f"{a+1}-{b+1}-{c+1}" for a, b, c in PERMS])
VALID = ("2025-07-01", "2025-12-31"); TEST = ("2026-01-01", "2026-11-30")
N_TICKETS = 13


def race_table():
    """date, jcd, rno, ci (index of the actual trifecta in PERMS, -1 if none), tri_pay, eligible (local filters)."""
    kr = pd.read_parquet(f"{W}/k_races.parquet", columns=["date", "jcd", "rno", "tri", "tri_pay"])
    kr["date"] = pd.to_datetime(kr.date)
    idx = {s: n for n, s in enumerate(PERM_STR)}
    kr["ci"] = kr.tri.map(idx).fillna(-1).astype(int)
    f = pd.read_parquet(f"{W}/features.parquet", columns=["date", "jcd", "rno", "lane", "motor_2", "rc_n", "wind", "ex_time"])
    f = f[(f.date >= VALID[0]) & (f.date <= TEST[1])]
    g = f.groupby(["date", "jcd", "rno"])
    el = pd.DataFrame({"n": g.size(), "ex": g.ex_time.count(), "m0": g.motor_2.apply(lambda s: (s.fillna(0) <= 0).any()),
                       "rc0": g.rc_n.apply(lambda s: (s.fillna(0) <= 0).any()), "wind": g.wind.max()}).reset_index()
    el["eligible"] = (el.n == 6) & (el.ex == 6) & ~el.m0 & ~el.rc0 & (el.wind.fillna(0) <= 4)
    return el[["date", "jcd", "rno", "eligible"]].merge(kr[["date", "jcd", "rno", "ci", "tri_pay"]], on=["date", "jcd", "rno"], how="left")


def load_npz_list(paths):
    """Geometric mean of several saved prediction files (same as production's averaging on the log scale)."""
    L = None; keys = None
    for p in paths:
        z = np.load(p)
        k = pd.DataFrame({"date": pd.to_datetime(z["date"].astype(str)), "jcd": z["jcd"].astype(int), "rno": z["rno"].astype(int)})
        lc = np.log(np.clip(z["C"].astype(np.float64), 1e-12, 1))
        if L is None: L, keys = lc, k
        else:
            assert (keys.values == k.values).all(); L += lc
    C = np.exp(L / len(paths)); C /= C.sum(1, keepdims=True)
    return keys, C


def blend(Ca, Cb, w=0.5):
    S = w * np.log(np.clip(Ca, 1e-9, 1)) + (1 - w) * np.log(np.clip(Cb, 1e-9, 1))
    S -= S.max(1, keepdims=True); C = np.exp(S); return C / C.sum(1, keepdims=True)


def score(keys, C, races, per_day=18.0, thr=None, prod_bt=None, label=""):
    """keys: date/jcd/rno per row of C. Returns dict of valid/test metrics at the threshold giving per_day races/day on valid."""
    d = keys.merge(races, on=["date", "jcd", "rno"], how="left")
    o = np.argsort(-C, 1)[:, :N_TICKETS]
    conf = np.take_along_axis(C, o, 1).sum(1)
    ci = d.ci.fillna(-1).astype(int).values
    hit = (o == ci[:, None]).any(1)
    ok = d.eligible.fillna(False).values & (ci >= 0)
    isv = ((d.date >= VALID[0]) & (d.date <= VALID[1])).values
    ist = ((d.date >= TEST[0]) & (d.date <= TEST[1])).values
    if thr is None:
        nd = d.date[isv].nunique(); k = int(round(per_day * nd))
        cv = np.sort(conf[isv & ok])[::-1]; thr = float(cv[min(k, len(cv)) - 1])
    out = dict(label=label, thr=thr)
    for nm, m in (("valid", isv), ("test", ist)):
        s = m & ok & (conf >= thr); nd = d.date[m].nunique()
        pay = np.where(hit[s], d.tri_pay.values[s], 0.0)
        r = dict(n=int(s.sum()), per_day=round(s.sum() / nd, 1), hit=round(float(hit[s].mean()), 4),
                 roi_equal=round(float(pay.sum() / (100 * N_TICKETS * s.sum())), 4),
                 ll=round(float(np.log(np.clip(C[m & (ci >= 0), ci[m & (ci >= 0)]], 1e-12, 1)).mean()), 4))
        if prod_bt is not None and nm == "test":   # production's odds-based stakes, only for races where its backtest has the odds
            sel = d[s][["date", "jcd", "rno"]].assign(h=hit[s])
            j = sel.merge(prod_bt, on=["date", "jcd", "rno"], how="inner")
            j = j[j.odds_ok]
            if len(j):
                # same tickets as production? odds stakes are only valid when this model picked production's tickets
                r["odds_subset_n"] = int(len(j))
        out[nm] = r
    return out


def prod_backtest():
    b = pd.read_csv(f"{W}/bt_test_mix13.csv.gz"); b["date"] = pd.to_datetime(b.date)
    return b
