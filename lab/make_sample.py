"""Check file for the paper record: run the frozen CPU predictor (lab/labmodel.py) on a few November 2026 days, building each
day's input the way production does live (features + mixmodel.rating_state/add_rating_feats/flags), and write
lab/sample/sample_YYYYMMDD.csv (one row per race: buy / skip, tickets, yen) plus results for checking.
Also checks the CPU numbers against the GPU training run's own predictions and times the CPU run.

NOTE: these November days are inside the model's tuning period (2026-11-01..12-06), so the hit/return shown here is
NOT a fair test; the file is for checking that the pipeline and the rules work. Fair tests are in lab/README.md.
Usage (from the repo root, YOSO_ROOT set):  python lab/make_sample.py 2026-11-26 2026-11-27 2026-11-28"""
import os, sys, time
import numpy as np, pandas as pd
ROOT = os.environ["YOSO_ROOT"]; sys.path.insert(0, os.path.join(ROOT, "src", "scripts")); sys.path.insert(0, os.path.join(ROOT, "lab"))
import mixmodel as MX, labmodel as LM
W = os.path.join(ROOT, "work"); OUT = os.path.join(ROOT, "lab", "sample"); os.makedirs(OUT, exist_ok=True)
days = [pd.Timestamp(d) for d in (sys.argv[1:] or ["2026-11-26", "2026-11-27", "2026-11-28"])]

t0 = time.time(); M = LM.load(); print(f"load models {time.time() - t0:.1f}s")
kb = pd.read_parquet(f"{W}/k_boats.parquet"); kb["date"] = pd.to_datetime(kb.date)
bb = pd.read_parquet(f"{W}/b_boats.parquet"); bb["date"] = pd.to_datetime(bb.date)
fe = pd.read_parquet(f"{W}/features.parquet")
kr = pd.read_parquet(f"{W}/k_races.parquet", columns=["date", "jcd", "rno", "tri", "tri_pay", "tan", "tan_pay", "qui", "qui_pay"]); kr["date"] = pd.to_datetime(kr.date)

# GPU training-run predictions for the same races (tuning period), to check the CPU predictor reproduces them
def npz(p):
    z = np.load(p); k = pd.DataFrame({"date": pd.to_datetime(z["date"].astype(str)), "jcd": z["jcd"].astype(int), "rno": z["rno"].astype(int)}); return k, z["C"].astype(np.float64)
kh, Chg = npz(f"{W}/lab_preds/preds_final_hist.npz"); kg, Cgg = npz(f"{W}/lab_preds/preds_final_gbm.npz")
assert (kh.values == kg.values).all()
Cgpu = LM.blend(Chg, Cgg, M["rules"]["model"]["w_hist"]); gix = {(r.date, r.jcd, r.rno): n for n, r in enumerate(kh.itertuples())}

summ = []
for day in days:
    part = fe[fe.date == day].copy()
    part = part[part.groupby(["jcd", "rno"])["lane"].transform("size") == 6].sort_values(["jcd", "rno", "lane"])
    t1 = time.time()
    rst = MX.rating_state(kb, bb, day, cache=os.path.join(W, "lab_rating_cache.npz"))
    df = MX.flags(MX.add_rating_feats(part, rst)); t2 = time.time()
    out, (k6, C) = LM.predict(df, kb, M, return_probs=True); t3 = time.time()
    # agreement with the GPU run (same races)
    ii = [gix.get((day, int(j), int(r))) for j, r in zip(k6.jcd, k6.rno)]; m = np.array([i is not None for i in ii])
    G = Cgpu[[i for i in ii if i is not None]]
    diff = np.abs(C[m] - G).max(); top_same = (C[m].argmax(1) == G.argmax(1)).mean()
    # results, for checking only
    r = out.merge(kr[kr.date == day].drop(columns="date"), on=["jcd", "rno"], how="left")
    def f1_ret(x):
        if not x.f1_buy or not isinstance(x.tri, str): return 0
        return sum(int(y) / 100 * x.tri_pay for t, y in (s.split(":") for s in x.f1_tickets.split()) if t == x.tri)
    def f2_ret(x):
        if not x.f2_buy: return 0
        w, y = x.f2_win.split(":"); v = int(y) / 100 * x.tan_pay if w == str(x.tan) else 0
        return v + sum(int(y) / 100 * x.qui_pay for q, y in (s.split(":") for s in x.f2_quinella.split()) if q.replace("=", "-") == str(x.qui))
    r["f1_return"] = r.apply(f1_ret, axis=1).round().astype(int); r["f2_return"] = r.apply(f2_ret, axis=1).round().astype(int)
    r = r.rename(columns={"tri": "result_3t", "tri_pay": "pay_3t", "tan": "result_win", "tan_pay": "pay_win", "qui": "result_qui", "qui_pay": "pay_qui"})
    fn = os.path.join(OUT, f"sample_{day:%Y%m%d}.csv"); r.to_csv(fn, index=False, encoding="utf-8-sig")
    b1, b2 = r[r.f1_buy], r[r.f2_buy]
    summ.append(dict(day=f"{day:%Y-%m-%d}", races=len(r), cpu_sec_per_race=round((t3 - t2) / max(len(k6), 1), 2), rating_sec=round(t2 - t1, 1),
                     max_prob_diff_vs_gpu=float(f"{diff:.1e}"), same_top_order=round(float(top_same), 3),
                     f1_races=len(b1), f1_hit=int((b1.f1_return > 0).sum()), f1_yen=int(b1.f1_yen.sum()), f1_return=int(b1.f1_return.sum()),
                     f2_races=len(b2), f2_hit=int((b2.f2_return > 0).sum()), f2_yen=int(b2.f2_yen.sum()), f2_return=int(b2.f2_return.sum())))
    print(summ[-1], "->", fn, flush=True)
pd.DataFrame(summ).to_csv(os.path.join(OUT, "summary.csv"), index=False)
print(pd.DataFrame(summ).to_string(index=False))
