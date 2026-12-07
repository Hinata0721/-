"""Run production's own data preparation (big_model2.load, variant nn_emb) once and cache the arrays for GPU training."""
import os, sys, time
import numpy as np
ROOT = os.environ["YOSO_ROOT"]
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import big_model2 as B2

t = time.time()
df, feats, races, y, part = B2.load()
fx = feats + B2.RATE + B2.FLAGS                      # same inputs as production's nn_emb
Xf = df[fx].to_numpy(np.float32).reshape(-1, 6, len(fx))
num_idx = np.array([n for n, f in enumerate(fx) if f != "jcd"])
np.savez_compressed(os.path.join(B2.W, "lab_data.npz"), Xf=Xf, num_idx=num_idx, fx=np.array(fx),
                    jcd=df["jcd"].to_numpy().reshape(-1, 6)[:, 0].astype(np.int64),
                    toban=df["toban"].to_numpy().reshape(-1, 6).astype(np.int64), y=y.astype(np.int64), part=part.astype(np.int64),
                    date=races.date.dt.strftime("%Y%m%d").astype(int).values, jcd_r=races.jcd.values.astype(int), rno=races.rno.values.astype(int))
print(f"races train {(part==0).sum()} valid {(part==1).sum()} test {(part==2).sum()}, features {len(fx)}, {time.time()-t:.0f}s")
