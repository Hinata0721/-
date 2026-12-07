"""Candidate races for the odds download: on each day, the PER_DAY most confident eligible races by 13-ticket coverage,
under production's model and under the history blend (union). Only these races' 3連単 odds pages are fetched."""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
PER_DAY = int(os.environ.get("PER_DAY", 20))
races = H.race_table(); res = os.path.join(H.W, "mixres"); lp = os.path.join(H.W, "lab_preds")
kg, Cg = H.load_npz_list(sorted(glob.glob(f"{res}/preds_gbm_rate_p*.npz")))
kn, Cn = H.load_npz_list(sorted(glob.glob(f"{res}/preds_nn_emb_p*.npz")))
def wavg(items):
    L = sum(n * np.log(np.clip(H.load_npz_list([f"{lp}/preds_{t}.npz"])[1], 1e-12, 1)) for t, n in items) / sum(n for _, n in items)
    C = np.exp(L - L.max(1, keepdims=True)); return C / C.sum(1, keepdims=True)
d = kg.merge(races, on=["date", "jcd", "rno"], how="left")
pick = np.zeros(len(d), bool)
for C in (H.blend(Cn, Cg), H.blend(wavg([("hist_h15", 3), ("hist_h15_s4_30", 27)]), Cg, 0.6)):
    c13 = np.sort(C, 1)[:, ::-1][:, :13].sum(1)
    t = d.assign(c=c13)[d.eligible.fillna(False) & (d.ci >= 0)]
    top = t.sort_values("c", ascending=False).groupby("date").head(PER_DAY).index
    pick[top] = True
cand = d.loc[pick, ["date", "jcd", "rno"]].sort_values(["date", "jcd", "rno"])
cand.to_csv(os.path.join(H.W, "lab_odds_candidates.csv"), index=False)
per = cand.groupby("date").size()
print(f"candidates {len(cand)} races on {per.size} days ({per.mean():.1f}/day); "
      f"valid {(cand.date < H.TEST[0]).sum()}, test {(cand.date >= H.TEST[0]).sum()}; at 3 s/page about {len(cand)*3/3600:.1f} h")
