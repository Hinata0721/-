"""Score lab runs with the common harness. Usage: python gpu/score.py TAG [TAG ...]
For each run: alone, and mixed 50/50 with production's LightGBM part (the production recipe with the NN part replaced).
Also prints production's numbers for reference."""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

races = H.race_table()
res = os.path.join(H.W, "mixres"); lp = os.path.join(H.W, "lab_preds")
kg, Cg = H.load_npz_list(sorted(glob.glob(f"{res}/preds_gbm_rate_p*.npz")))
rows = []
def add(label, k, C):
    assert (k.values == kg.values).all()
    r = H.score(k, C, races, per_day=18.0, label=label)
    rows.append(dict(model=label, valid_ll=r["valid"]["ll"], test_ll=r["test"]["ll"], valid_hit=r["valid"]["hit"],
                     test_n_day=r["test"]["per_day"], test_hit=r["test"]["hit"], test_roi=r["test"]["roi_equal"]))
if "--prod" in sys.argv or len(sys.argv) == 1:
    kn, Cn = H.load_npz_list(sorted(glob.glob(f"{res}/preds_nn_emb_p*.npz")))
    add("PROD nn(30)+gbm(9)", kn, H.blend(Cn, Cg)); add("PROD nn(30)", kn, Cn)
    k1, C1 = H.load_npz_list([f"{res}/preds_nn_emb_p1.npz"]); add("PROD nn p1 (3 seeds)", k1, C1)
for t in [a for a in sys.argv[1:] if not a.startswith("--")]:
    paths = sorted(glob.glob(f"{lp}/preds_{t}.npz"))
    k, C = H.load_npz_list(paths)
    add(f"{t}", k, C); add(f"{t} + prod gbm", k, H.blend(C, Cg))
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string(index=False))
