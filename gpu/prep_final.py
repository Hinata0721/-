"""Data for the FROZEN model used in the 2-week paper record: production's own preparation (big_model2.load) with
train 2022-01-01..2026-10-31 and 2026-11-01..2026-12-06 as the early-stopping / tuning period (no test period).
Saves work/lab_data_final.npz (same layout as lab_data.npz)."""
import os, sys, time
import numpy as np
ROOT = os.environ["YOSO_ROOT"]; sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import big_model2 as B2
B2.TRAIN_FROM, B2.VALID_FROM, B2.TEST_FROM, B2.TEST_TO = "2022-01-01", "2026-11-01", "2026-12-07", "2026-12-06"
t = time.time()
df, feats, races, y, part = B2.load()
fx = feats + B2.RATE + B2.FLAGS
Xf = df[fx].to_numpy(np.float32).reshape(-1, 6, len(fx))
num_idx = np.array([n for n, f in enumerate(fx) if f != "jcd"])
np.savez_compressed(os.path.join(B2.W, "lab_data_final.npz"), Xf=Xf, num_idx=num_idx, fx=np.array(fx),
                    jcd=df["jcd"].to_numpy().reshape(-1, 6)[:, 0].astype(np.int64),
                    toban=df["toban"].to_numpy().reshape(-1, 6).astype(np.int64), y=y.astype(np.int64), part=part.astype(np.int64),
                    date=races.date.dt.strftime("%Y%m%d").astype(int).values, jcd_r=races.jcd.values.astype(int), rno=races.rno.values.astype(int))
print(f"races train {(part==0).sum()} tune {(part==1).sum()} test {(part==2).sum()}, last day {races.date.max()}, features {len(fx)}, {time.time()-t:.0f}s")
