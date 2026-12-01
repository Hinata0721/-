import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""Train win model, build 3連単 combo probabilities, select races by confidence, backtest.

Split (time-ordered, no shuffling):
  train : 2023-01-01 .. 2025-06-30
  valid : 2025-07-01 .. 2025-12-31   (thresholds / PL exponents tuned here only)
  test  : 2026-01-01 .. 2026-11-30   (touched once, for reported figures)
"""
import itertools, json, math, sys
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, ROOT + "/src/scripts")
from features import FEATS_V2 as FEATS

W = ROOT + "/work"
PERMS = np.array(list(itertools.permutations(range(6), 3)))  # 120 x 3

def wilson(k, n, z=1.96):
    if n == 0: return (None, None)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)

def load():
    df = pd.read_parquet(f"{W}/features.parquet")
    key = ["date", "jcd", "rno"]
    ok = df.groupby(key)["lane"].transform("size") == 6
    ok &= df.groupby(key)["ex_time"].transform(lambda s: s.notna().all()) if False else df.groupby(key)["ex_time"].transform("count") == 6
    df = df[ok].copy()
    df["win"] = (df["finish"] == 1).astype(int)
    df = df.sort_values(key + ["lane"]).reset_index(drop=True)
    return df

def split(df):
    tr = df[df.date < "2025-07-01"]; va = df[(df.date >= "2025-07-01") & (df.date < "2026-01-01")]
    te = df[df.date >= "2026-01-01"]
    return tr, va, te

def train(tr, va):
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1)
    dtr = lgb.Dataset(tr[FEATS], tr["win"], categorical_feature=["jcd"])
    dva = lgb.Dataset(va[FEATS], va["win"], categorical_feature=["jcd"], reference=dtr)
    m = lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m

def race_probs(df, m):
    raw = m.predict(df[FEATS], num_iteration=m.best_iteration)
    P = raw.reshape(-1, 6)
    P = P / P.sum(1, keepdims=True)
    return P

def combo_probs(P, a, b):
    """Plackett-Luce with discounted strengths for 2nd/3rd (Benter-style)."""
    Pa = P ** a; Pb = P ** b
    i, j, k = PERMS[:, 0], PERMS[:, 1], PERMS[:, 2]
    p1 = P[:, i]
    p2 = Pa[:, j] / (Pa.sum(1, keepdims=True) - Pa[:, i])
    p3 = Pb[:, k] / (Pb.sum(1, keepdims=True) - Pb[:, i] - Pb[:, j])
    C = p1 * p2 * p3
    return C / C.sum(1, keepdims=True)

def actual_index(races):
    lut = {tuple(p): n for n, p in enumerate(PERMS)}
    out = []
    for t in races["tri"]:
        if t is None or not isinstance(t, str):
            out.append(-1); continue
        a, b, c = (int(x) - 1 for x in t.split("-"))
        out.append(lut[(a, b, c)])
    return np.array(out)

def fit_ab(P, idx):
    best = None
    for a in np.arange(0.5, 1.21, 0.05):
        for b in np.arange(0.4, 1.21, 0.05):
            C = combo_probs(P, a, b)
            ll = np.log(C[np.arange(len(idx)), idx] + 1e-12).mean()
            if best is None or ll > best[0]: best = (ll, a, b)
    return best

def race_table(df, P, C):
    races = df.groupby(["date", "jcd", "rno"], sort=False).first().reset_index()
    idx = actual_index(races)
    order = np.argsort(-C, axis=1)
    sortedC = np.take_along_axis(C, order, 1)
    rank_of_actual = np.full(len(races), 999)
    valid = idx >= 0
    pos = np.argmax(order == idx[:, None], axis=1)
    rank_of_actual[valid] = pos[valid] + 1
    races["rank_actual"] = rank_of_actual
    races["valid"] = valid
    races["cum"] = list(np.cumsum(sortedC, 1))
    races["order"] = list(order)
    races["p1"] = list(P)
    return races

NS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]

def evaluate(races, N, thr):
    conf = np.array([c[N - 1] for c in races["cum"]])
    sel = races[(conf >= thr) & races["valid"]]
    n = len(sel); k = int((sel["rank_actual"] <= N).sum())
    pay = sel.loc[sel["rank_actual"] <= N, "tri_pay"].sum()
    inv = n * N * 100
    lo, hi = wilson(k, n)
    return dict(N=N, thr=round(float(thr), 4), races=n, hits=k, hit=k / n if n else None, ci_lo=lo, ci_hi=hi,
                invest=inv, payout=int(pay), roi=pay / inv if inv else None,
                skip_rate=1 - n / max(1, int(races["valid"].sum())), days=int(sel["date"].nunique()))

def choose_thr(races_va, N, target, min_n=60):
    conf = np.array([c[N - 1] for c in races_va["cum"]])
    hit = (races_va["rank_actual"].values <= N)
    v = races_va["valid"].values
    o = np.argsort(-conf); conf_s = conf[o]; hit_s = hit[o] & v[o]; v_s = v[o]
    cn = np.cumsum(v_s); ck = np.cumsum(hit_s)
    rate = ck / np.maximum(cn, 1)
    ok = np.where((rate >= target) & (cn >= min_n))[0]
    if len(ok) == 0: return None
    return float(conf_s[ok.max()])

if __name__ == "__main__":
    df = load()
    tr, va, te = split(df)
    print("races train/valid/test", len(tr) // 6, len(va) // 6, len(te) // 6)
    m = train(tr, va)
    m.save_model(f"{W}/win_model_v2.txt")
    Pva = race_probs(va, m); Pte = race_probs(te, m)
    rva_tmp = va.groupby(["date", "jcd", "rno"], sort=False).first().reset_index()
    idx_va = actual_index(rva_tmp)
    ll, a, b = fit_ab(Pva[idx_va >= 0], idx_va[idx_va >= 0])
    print("PL exponents a=%.2f b=%.2f ll=%.4f" % (a, b, ll))
    Cva = combo_probs(Pva, a, b); Cte = combo_probs(Pte, a, b)
    rva = race_table(va, Pva, Cva); rte = race_table(te, Pte, Cte)
    # win-model sanity: top pick accuracy
    for name, r in [("valid", rva), ("test", rte)]:
        top = np.array([np.argmax(p) for p in r["p1"]])
        winner = np.array([int(t[0]) - 1 if isinstance(t, str) else -1 for t in r["tri"]])
        print(name, "1着本命的中", (top == winner).mean().round(4), "3連単1点", (r.rank_actual == 1).mean().round(4))
    res = []
    for target in [0.8, 0.7]:
        for N in NS:
            thr = choose_thr(rva, N, target)
            if thr is None:
                res.append(dict(target=target, N=N, note="validで目標到達の閾値なし")); continue
            ev = evaluate(rva, N, thr); et = evaluate(rte, N, thr)
            res.append(dict(target=target, N=N, thr=thr,
                            va_races=ev["races"], va_hit=ev["hit"], va_roi=ev["roi"],
                            te_races=et["races"], te_hits=et["hits"], te_hit=et["hit"], te_ci_lo=et["ci_lo"], te_ci_hi=et["ci_hi"],
                            te_roi=et["roi"], te_skip=et["skip_rate"], te_days=et["days"]))
    out = pd.DataFrame(res)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(out.round(3).to_string())
    out.to_csv(f"{W}/backtest_summary_v2.csv", index=False)
    json.dump(dict(a=a, b=b), open(f"{W}/pl_ab_v2.json", "w"))
    rva.drop(columns=["cum", "order", "p1"]).assign(cum=[list(c) for c in rva["cum"]], order=[list(map(int, o)) for o in rva["order"]], p1=[list(p) for p in rva["p1"]]).to_pickle(f"{W}/races_valid_v2.pkl")
    rte.drop(columns=["cum", "order", "p1"]).assign(cum=[list(c) for c in rte["cum"]], order=[list(map(int, o)) for o in rte["order"]], p1=[list(p) for p in rte["p1"]]).to_pickle(f"{W}/races_test_v2.pkl")
    imp = pd.Series(m.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
    print(imp.head(15))
