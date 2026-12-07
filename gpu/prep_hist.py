"""Race-history inputs for the GPU model: for every boat in lab_data.npz, the indices of that racer's last H starts.

Leakage guard: a start is included only if its date is strictly BEFORE the race day being predicted (no same-day results,
so the race itself and every later race that day are excluded). Checked by an assertion below.

Per-start features (all known once that past race was over): finish (1-6 one-hot, flying, late/absent, disqualified/other),
assigned lane and actual course (one-hot), course != lane, start timing (+ missing flag), exhibition time relative to that
race's mean and its rank in that race, venue id, day number (the model turns it into "days ago").
Saves work/lab_hist.npz: S (n_starts, F) float16, sday (n_starts,) int32, sjcd (n_starts,) int64, hidx (n_races, 6, H) int32 (-1 = none).
"""
import os, time
import numpy as np, pandas as pd

ROOT = os.environ["YOSO_ROOT"]; W = os.path.join(ROOT, "work"); H = int(os.environ.get("H", 30))
DATA = os.environ.get("DATA", "lab_data.npz"); OUTF = os.environ.get("OUTF", "lab_hist.npz")
t0 = time.time()
k = pd.read_parquet(f"{W}/k_boats.parquet")
k = k[pd.to_datetime(k.date) <= os.environ.get("HIST_TO", "2099-12-31")]
k["date"] = pd.to_datetime(k.date)
k = k.sort_values(["toban", "date", "jcd", "rno"]).reset_index(drop=True)
import sys; sys.path.insert(0, os.path.join(ROOT, "lab")); import histfeat
S = histfeat.start_features(k).astype(np.float16)                 # same code as the CPU predictor (lab/histfeat.py)
day = ((k.date - pd.Timestamp("2000-01-01")).dt.days).values.astype(np.int32)

# racer's starts are contiguous after the sort; find, for each target boat, the first start of that racer on/after the race day
z = np.load(f"{W}/{DATA}")
tdate = pd.to_datetime(z["date"].astype(str)); tday = ((tdate - pd.Timestamp("2000-01-01")).days).values.astype(np.int64)
tb = z["toban"]                                                     # (n_races, 6)
key_s = k.toban.values.astype(np.int64) * 100000 + day              # sorted ascending (toban, day)
assert (np.diff(key_s) >= 0).all()
key_t = tb.astype(np.int64) * 100000 + tday[:, None]
end = np.searchsorted(key_s, key_t.ravel(), side="left")            # first start of this racer on or after the race day
beg = np.searchsorted(key_s, tb.ravel().astype(np.int64) * 100000, side="left")   # racer's first start
idx = end[:, None] - H + np.arange(H)[None, :]
idx = np.where(idx >= beg[:, None], idx, -1).astype(np.int32)
# leakage check: every history start is the same racer and strictly before the race day
m = idx >= 0; rows = np.repeat(np.arange(len(end)), H).reshape(-1, H)
tday_b = np.repeat(tday, 6)
assert (k.toban.values[idx[m]] == tb.ravel()[rows[m]]).all()
assert (day[idx[m]] < tday_b[rows[m]]).all()
hidx = idx.reshape(len(tb), 6, H)
print(f"starts {len(k)}, features {S.shape[1]}, H {H}; boats with full history {np.mean(m.all(1)):.3f}, "
      f"with none {np.mean(~m.any(1)):.3f}; leakage check passed; {time.time()-t0:.0f}s")
np.savez(f"{W}/{OUTF}", S=S, sday=day, sjcd=k.jcd.values.astype(np.int64), hidx=hidx)
