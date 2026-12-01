import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""Compare feature sets / training ranges on the same split. Each variant: train LightGBM, fit PL exponents on valid,
threshold for 12 tickets at 80% on valid, evaluate on test (2026-01..11, equal stake). Saves races_{nm}_{tag}.pkl."""
import json, sys
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, ROOT + "/src/scripts")
import features as F
from model import race_probs, combo_probs, actual_index, fit_ab, race_table, choose_thr, evaluate

W = ROOT + "/work"

def run(tag, feats, train_from):
    df = pd.read_parquet(f"{W}/features.parquet")
    key = ["date", "jcd", "rno"]
    df = df[df.date <= "2026-11-30"]
    ok = (df.groupby(key)["lane"].transform("size") == 6) & (df.groupby(key)["ex_time"].transform("count") == 6)
    df = df[ok].copy(); df["win"] = (df["finish"] == 1).astype(int)
    df = df.sort_values(key + ["lane"]).reset_index(drop=True)
    tr = df[(df.date >= train_from) & (df.date < "2025-07-01")]
    va = df[(df.date >= "2025-07-01") & (df.date < "2026-01-01")]
    te = df[df.date >= "2026-01-01"]
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=1)
    dtr = lgb.Dataset(tr[feats], tr["win"], categorical_feature=["jcd"])
    dva = lgb.Dataset(va[feats], va["win"], categorical_feature=["jcd"], reference=dtr)
    m = lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    m.save_model(f"{W}/win_model_{tag}.txt")
    class _M:  # adapter for race_probs
        def __init__(s, m): s.m = m; s.best_iteration = m.best_iteration
        def predict(s, X, num_iteration=None): return s.m.predict(X, num_iteration=num_iteration)
    def probs(d):
        raw = m.predict(d[feats], num_iteration=m.best_iteration).reshape(-1, 6); return raw / raw.sum(1, keepdims=True)
    Pva, Pte = probs(va), probs(te)
    rv = va.groupby(key, sort=False).first().reset_index(); iv = actual_index(rv)
    ll, a, b = fit_ab(Pva[iv >= 0], iv[iv >= 0])
    rva = race_table(va, Pva, combo_probs(Pva, a, b)); rte = race_table(te, Pte, combo_probs(Pte, a, b))
    thr = choose_thr(rva, 12, 0.8)
    ev, et = evaluate(rva, 12, thr), evaluate(rte, 12, thr)
    for nm, r in (("valid", rva), ("test", rte)):
        r.drop(columns=["cum", "order", "p1"]).assign(cum=[list(c) for c in r["cum"]], order=[list(map(int, o)) for o in r["order"]],
                                                      p1=[list(p) for p in r["p1"]]).to_pickle(f"{W}/races_{nm}_{tag}.pkl")
    imp = pd.Series(m.feature_importance("gain"), index=feats); imp = (imp / imp.sum() * 100).sort_values(ascending=False)
    res = dict(tag=tag, n_feats=len(feats), train_from=train_from, train_races=len(tr) // 6, valid_ll=round(ll, 5), a=a, b=b, thr=thr,
               va_n=ev["races"], va_hit=ev["hit"], va_roi=ev["roi"], te_n=et["races"], te_hit=et["hit"], te_roi=et["roi"],
               te_lo=et["ci_lo"], te_hi=et["ci_hi"], imp=imp.round(3).to_dict())
    json.dump(res, open(f"{W}/cmp_{tag}.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(tag, {k: v for k, v in res.items() if k != "imp"})
    return res

if __name__ == "__main__":
    tag = sys.argv[1]; fs = {"v2": F.FEATS_V2, "v3": F.FEATS_V3, "v4": F.FEATS_V4}[sys.argv[2]]
    run(tag, fs, sys.argv[3])
