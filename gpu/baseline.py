"""Rebuild production's held-out predictions (mix of 30 NNs + 9 LightGBMs) and score them with the common harness.
Also checks the harness against production's own backtest (work/bt_test_mix13.csv.gz) at production's threshold."""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

res = os.path.join(H.W, "mixres")
kn, Cn = H.load_npz_list(sorted(glob.glob(f"{res}/preds_nn_emb_p*.npz")))
kg, Cg = H.load_npz_list(sorted(glob.glob(f"{res}/preds_gbm_rate_p*.npz")))
assert (kn.values == kg.values).all()
C = H.blend(Cn, Cg)
races = H.race_table()
np.savez_compressed(os.path.join(H.W, "lab_prod_mix.npz"), C=C.astype(np.float32), date=kn.date.dt.strftime("%Y%m%d").astype(int).values,
                    jcd=kn.jcd.values, rno=kn.rno.values)

# 1) check against production's backtest at production's threshold (production also skips on exhibition entry / parts)
cfg = json.load(open(os.path.join(H.W, "engine_config.json")))
pb = H.prod_backtest()
o = np.argsort(-C, 1)[:, :13]; conf = np.take_along_axis(C, o, 1).sum(1)
mine = kn.assign(conf=conf)
j = pb.merge(mine, on=["date", "jcd", "rno"], how="left", suffixes=("_prod", "_mine"))
print(f"production backtest races found in rebuilt predictions: {j.conf_mine.notna().sum()}/{len(j)}; "
      f"max |conf diff| {np.nanmax(np.abs(j.conf_prod - j.conf_mine)):.2e}")

# 2) common scoring at 18 races/day and at production's actual volume
rep = {}
for nm, C_ in (("prod_mix", C), ("prod_nn_only", Cn), ("prod_gbm_only", Cg)):
    for pdv in (18.0,):
        r = H.score(kn, C_, races, per_day=pdv, label=nm); rep[f"{nm}@{pdv}"] = r; print(json.dumps(r, ensure_ascii=False))
r = H.score(kn, C, races, thr=cfg["thr"], label="prod_mix@prod_thr"); rep["prod_mix@prod_thr"] = r; print(json.dumps(r, ensure_ascii=False))
json.dump(rep, open(os.path.join(H.W, "lab_baseline.json"), "w"), indent=1)
