"""lab_data with the public 直前情報 (work/lab_previews.parquet) added. Same races and row order as lab_data.npz
(train 2022-01..2025-06, valid 2025-07..12, test 2026-01..11-30), so lab_hist.npz still lines up.
Changes: wind / wave = the 直前情報 values (what production sees before the deadline; K-file value only if missing).
New per-boat inputs (all shown on the 直前情報 page before the deadline; production's parser already reads them):
  pv_st (exhibition ST, flying = negative), pv_st_f, pv_st_dev, pv_st_rank, pv_course, pv_moved (course != lane),
  pv_cdiff (course - lane), pv_tilt, pv_wadj, pv_wdir, pv_weather.  Also saves wind_pv per race for the skip rule."""
import os, sys, time
import numpy as np, pandas as pd
ROOT = os.environ["YOSO_ROOT"]; sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import big_model2 as B2
t = time.time()
df, feats, races, y, part = B2.load()
p = pd.read_parquet(os.path.join(B2.W, "lab_previews.parquet"))
df = df.merge(p, on=["date", "jcd", "rno", "lane"], how="left"); assert len(df) == len(races) * 6
df = df.sort_values(["date", "jcd", "rno", "lane"]).reset_index(drop=True)
df["wind_k"] = df["wind"]; df["wind"] = df.pv_wind.fillna(df.wind); df["wave"] = df.pv_wave.fillna(df.wave)
g = df.groupby(["date", "jcd", "rno"])
df["pv_st_f"] = (df.pv_st < 0).astype(float); df.loc[df.pv_st.isna(), "pv_st_f"] = np.nan
df["pv_st_dev"] = df.pv_st - g.pv_st.transform("mean"); df["pv_st_rank"] = g.pv_st.rank(method="min")
df["pv_moved"] = (df.pv_course != df.lane).astype(float); df.loc[df.pv_course.isna(), "pv_moved"] = np.nan
df["pv_cdiff"] = df.pv_course - df.lane
PV = ["pv_st", "pv_st_f", "pv_st_dev", "pv_st_rank", "pv_course", "pv_moved", "pv_cdiff", "pv_tilt", "pv_wadj", "pv_wdir", "pv_weather"]
fx = feats + B2.RATE + B2.FLAGS + PV
z0 = np.load(os.path.join(B2.W, "lab_data.npz"))
assert (df["toban"].to_numpy().reshape(-1, 6) == z0["toban"]).all(), "row order differs from lab_data.npz"
Xf = df[fx].to_numpy(np.float32).reshape(-1, 6, len(fx))
np.savez_compressed(os.path.join(B2.W, "lab_data_pv.npz"), Xf=Xf, num_idx=np.array([n for n, f in enumerate(fx) if f != "jcd"]), fx=np.array(fx),
                    jcd=z0["jcd"], toban=z0["toban"], y=z0["y"], part=z0["part"], date=z0["date"], jcd_r=z0["jcd_r"], rno=z0["rno"],
                    wind_pv=df["wind"].to_numpy().reshape(-1, 6).max(1), wind_k=df["wind_k"].to_numpy().reshape(-1, 6).max(1))
df[["date", "jcd", "rno", "lane"] + PV + ["wind", "wave"]].to_parquet(os.path.join(B2.W, "lab_pv_feats.parquet"), index=False)
print(f"features {len(fx)} (+{len(PV)} new, wind/wave from 直前情報); exhibition ST present {df.pv_st.notna().mean():.4f}; {time.time()-t:.0f}s")
