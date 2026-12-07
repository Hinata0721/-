"""CPU predictor for the 2-week paper record of the two lab forms (no GPU, no torch).

  Form 1: 3連単, the number of tickets changes per race (history model + LightGBM).
  Form 2: 単勝 1 ticket + 2連複 up to 2 tickets (same model).

Needs: numpy, pandas, scipy, lightgbm (versions in lab/README.md) and production's src/scripts/big_model.py (unchanged).
Input = the same per-boat frame production's mix model receives in predict.py, i.e. after
    mixmodel.flags(mixmodel.add_rating_feats(part, rating_state))
(6 rows per race, sorted by jcd, rno, lane; columns FEATS_V3 + RATE + FLAGS + wind, rc_n, motor_2, ex_time, toban, date),
plus work/k_boats.parquet for the racers' past starts (only days before the race day are used).

    import labmodel
    M = labmodel.load()
    out = labmodel.predict(day_df, kb, M)      # one row per race: buy / skip, tickets, yen for both forms
"""
import gzip, itertools, json, os, sys
import numpy as np, pandas as pd
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import histfeat

PERMS = np.array(list(itertools.permutations(range(6), 3)))
PERM_STR = ["-".join(str(x + 1) for x in p) for p in PERMS]
WIN_OF = PERMS[:, 0]
QUI_LABELS = sorted({"=".join(str(x + 1) for x in sorted(p[:2])) for p in PERMS})
QUI_OF = np.array([QUI_LABELS.index("=".join(str(x + 1) for x in sorted(p[:2]))) for p in PERMS])


# ---------------- loading ----------------
def load(md=os.path.join(HERE, "models")):
    rules = json.load(open(os.path.join(HERE, "rules.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(md, "nn_meta.json")))
    nn = []
    for s in meta["seeds"]:
        z = np.load(os.path.join(md, f"nn_seed{s}.npz")); nn.append({k: z[k].astype(np.float64) for k in z.files})
    import lightgbm as lgb
    gb = []
    for s in rules["model"]["gbm_seeds"]:
        j = json.load(open(os.path.join(md, f"gbm_seed{s}.json")))
        bst = lambda nm: lgb.Booster(model_str=gzip.open(os.path.join(md, f"gbm_seed{s}_{nm}.txt.gz"), "rt").read())
        gb.append(dict(win=bst("win"), m2=bst("m2"), m3=bst("m3"), **j))
    return dict(rules=rules, meta=meta, nn=nn, gb=gb)


# ---------------- network (numpy copy of gpu/train_nn.py's Net, eval mode) ----------------
def _gelu(x): return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))
def _ln(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True); return (x - m) / np.sqrt(v + eps) * w + b
def _lsm(z, axis):
    mx = z.max(axis, keepdims=True); return z - mx - np.log(np.exp(z - mx).sum(axis, keepdims=True))
def _lin(P, x, n): return x @ P[n + ".weight"].T + P[n + ".bias"]

def _encoder(P, pre, h, nl, nhead, pad=None):
    """torch TransformerEncoder (post-norm, GELU). pad: (B,S) True = ignore this position as a key."""
    B, S, D = h.shape; hd = D // nhead
    for l in range(nl):
        p = f"{pre}.layers.{l}."
        qkv = h @ P[p + "self_attn.in_proj_weight"].T + P[p + "self_attn.in_proj_bias"]
        q, k, v = (qkv[..., i * D:(i + 1) * D].reshape(B, S, nhead, hd).transpose(0, 2, 1, 3) for i in range(3))
        a = q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd)
        if pad is not None: a = np.where(pad[:, None, None, :], -np.inf, a)
        a = np.exp(_lsm(a, -1))
        o = (a @ v).transpose(0, 2, 1, 3).reshape(B, S, D)
        h = _ln(h + _lin(P, o, p + "self_attn.out_proj"), P[p + "norm1.weight"], P[p + "norm1.bias"])
        h = _ln(h + _lin(P, _gelu(_lin(P, h, p + "linear1")), p + "linear2"), P[p + "norm2.weight"], P[p + "norm2.bias"])
    return h

def _hist(P, meta, Sh, sday, sjcd, ok, tday, jcd):
    n, _, H, F = Sh.shape; HD = meta["HD"]
    age = (np.log1p(np.maximum(tday - sday, 1).astype(np.float64)) / 6)[..., None]
    same = (sjcd == jcd[:, None, None]).astype(np.float64)[..., None]
    e = _lin(P, np.concatenate([Sh, age, same], -1), "h_in") + P["h_ven.weight"][sjcd] + P["h_pos.weight"][1:][None, None]
    e = e.reshape(n * 6, H, HD)
    e = np.concatenate([np.broadcast_to(P["h_cls"] + P["h_pos.weight"][:1][None], (n * 6, 1, HD)), e], 1)
    pad = np.concatenate([np.zeros((n * 6, 1), bool), ~ok.reshape(n * 6, H)], 1)
    return _lin(P, _encoder(P, "h_enc", e, meta["HL"], meta["hist_heads"], pad)[:, 0], "h_out").reshape(n, 6, -1)

def _net(P, meta, X, jcd, tb, hist_in):
    n = len(X)
    h = _lin(P, _gelu(_lin(P, X, "inp.0")), "inp.2") + P["lane.weight"][np.arange(6)][None] + P["ven.weight"][jcd][:, None, :] + P["rac.weight"][tb]
    h = h + _hist(P, meta, *hist_in)
    return _lin(P, _gelu(_lin(P, _encoder(P, "enc", h, meta["NL"], meta["HEADS"]), "head.0")), "head.2")

def _combos(o):
    i, j, k = PERMS.T; ar = np.arange(6)
    L1 = _lsm(o[..., 0], 1)
    e2 = np.repeat(o[:, None, :, 1], 6, 1).copy(); e2[:, ar, ar] = -1e9; L2 = _lsm(e2, 2)
    e3 = np.broadcast_to(o[:, None, None, :, 2], (len(o), 6, 6, 6)).copy(); e3[:, ar, :, ar] = -1e9; e3[:, :, ar, ar] = -1e9
    L3 = _lsm(e3, 3)
    return L1[:, i] + L2[:, i, j] + L3[:, i, j, k]

def nn_probs(df, kb, M):
    meta = M["meta"]; n = len(df) // 6
    Xf = df[meta["fx"]].to_numpy(np.float64).reshape(n, 6, len(meta["fx"]))[:, :, meta["num_idx"]]
    miss = np.isnan(Xf)
    X = np.clip(np.nan_to_num((Xf - np.array(meta["mu"])) / np.array(meta["sd"]), nan=0.0), -6, 6)
    X = np.concatenate([X, miss[:, :, meta["mcol"]].astype(np.float64)], 2)
    jcd = df["jcd"].to_numpy().reshape(n, 6)[:, 0].astype(int)
    lut = {t: i + 1 for i, t in enumerate(meta["keep"])}
    tobans = df["toban"].to_numpy().astype(int).reshape(n, 6)
    tb = np.vectorize(lambda t: lut.get(int(t), 0))(tobans)
    days = pd.to_datetime(df["date"].to_numpy().reshape(n, 6)[:, 0])
    hist_in = [np.zeros((n, 6, meta["HN"], meta["n_hist_feat"])), np.zeros((n, 6, meta["HN"]), np.int64),
               np.zeros((n, 6, meta["HN"]), np.int64), np.zeros((n, 6, meta["HN"]), bool), np.zeros(n, np.int64)]
    for d in np.unique(days):                                           # history from days strictly before each race day
        m = days == d
        S, sday, sjcd, ok = histfeat.history_for_day(kb, tobans[m], d, meta["HN"])
        hist_in[0][m], hist_in[1][m], hist_in[2][m], hist_in[3][m] = S, sday, sjcd, ok
        hist_in[4][m] = histfeat.day_number(d)
    hi = hist_in[:4] + [hist_in[4][:, None, None]]
    L = np.mean([_combos(_net(P, meta, X, jcd, tb, (hi[0], hi[1], hi[2], hi[3], hi[4], jcd))) for P in M["nn"]], 0)
    C = np.exp(L - L.max(1, keepdims=True)); return C / C.sum(1, keepdims=True)

def gbm_probs(df, M):
    sys.path.insert(0, os.path.join(os.environ.get("YOSO_ROOT", os.path.dirname(HERE)), "src", "scripts"))
    import big_model as BM                                              # production's own conditional-model helpers
    n = len(df) // 6; ix = np.arange(n); Lg = []
    for g in M["gb"]:
        raw = g["win"].predict(df[g["fx"]]).reshape(-1, 6); W1 = raw / raw.sum(1, keepdims=True)
        Xf = df[g["fx"]].to_numpy(np.float32).reshape(n, 6, len(g["fx"])); Xc = df[g["ctx"]].to_numpy(np.float32).reshape(n, 6, len(g["ctx"]))
        P2, P3 = BM.cond_predict(g["m2"], g["m3"], Xf, Xc, ix)
        Lg.append(np.log(np.clip(BM.cond_combo(W1, P2, P3, g["a"], g["b"]), 1e-12, 1)))
    L = np.mean(Lg, 0); C = np.exp(L - L.max(1, keepdims=True)); return C / C.sum(1, keepdims=True)

def blend(Ch, Cg, w):
    S = w * np.log(np.clip(Ch, 1e-9, 1)) + (1 - w) * np.log(np.clip(Cg, 1e-9, 1))
    S -= S.max(1, keepdims=True); C = np.exp(S); return C / C.sum(1, keepdims=True)


# ---------------- rules ----------------
def eligible(df, R):
    """Skip conditions that do not depend on the model (same as the lab tests)."""
    g = df.groupby(["jcd", "rno"], sort=False)
    out = pd.DataFrame({"n": g.size(), "ex": g.ex_time.count(), "m0": g.motor_2.apply(lambda s: (s.fillna(0) <= 0).any()),
                        "rc0": g.rc_n.apply(lambda s: (s.fillna(0) <= 0).any()), "wind": g.wind.max()})
    why = np.where(out.n != 6, "6艇そろわない", np.where(out.ex != 6, "展示タイムが6艇そろわない",
          np.where(out.m0, "モーター2連率が0か不明の艇がいる", np.where(out.rc0, "近走の出走数が0の艇がいる",
          np.where(out.wind.fillna(0) > R["skip"]["wind_max"], f"風速{R['skip']['wind_max']}mを超える", "")))))
    return why

def round100(B, x, tot):
    return np.maximum(100, np.round(B * x / np.maximum(tot, 1e-12) / 100) * 100).astype(int)

def decide(C, R):
    """C: (n,120) 3連単 probabilities. Returns per-race decisions for both forms (lists of dicts)."""
    f1, f2 = R["form1"], R["form2"]; res = []
    Wp = np.zeros((len(C), 6)); np.add.at(Wp.T, WIN_OF, C.T)
    Qp = np.zeros((len(C), len(QUI_LABELS))); np.add.at(Qp.T, QUI_OF, C.T)
    for i in range(len(C)):
        o = np.argsort(-C[i], kind="stable"); ps = C[i][o]; K = int((np.cumsum(ps) < f1["q"]).sum() + 1)
        r = dict(f1_buy=K <= f1["kmax"], f1_K=K)
        if r["f1_buy"]:
            p = ps[:K]; yen = round100(f1["budget_per_ticket"] * K, p, p.sum())
            r["f1_tickets"] = " ".join(f"{PERM_STR[o[t]]}:{yen[t]}" for t in range(K)); r["f1_yen"] = int(yen.sum())
            r["f1_tickets_equal"] = " ".join(PERM_STR[o[t]] for t in range(K)); r["f1_yen_equal"] = 100 * K
        wo = np.argsort(-Wp[i], kind="stable"); qo = np.argsort(-Qp[i], kind="stable"); qs = Qp[i][qo]
        K2 = int((np.cumsum(qs) < f2["qui_q"]).sum() + 1); pw = Wp[i][wo[0]]
        r.update(f2_win_p=round(float(pw), 4), f2_K2=K2, f2_buy=bool(pw >= f2["win_p_min"] and K2 <= f2["qui_kmax"]))
        if r["f2_buy"]:
            pwm = pw * f2["win_weight"]; pq = qs[:K2]; tot = pwm + pq.sum(); B = f2["budget_per_ticket"] * (1 + K2)
            r["f2_win"] = f"{wo[0] + 1}:{round100(B, pwm, tot)}"
            r["f2_quinella"] = " ".join(f"{QUI_LABELS[qo[t]]}:{round100(B, pq[t], tot)}" for t in range(K2))
            r["f2_yen"] = int(round100(B, pwm, tot) + sum(round100(B, pq[t], tot) for t in range(K2))); r["f2_yen_equal"] = 100 * (1 + K2)
        res.append(r)
    return res, Wp, Qp

def predict(df, kb, M, return_probs=False):
    """df: one day's races as described at the top. kb: k_boats (history). Returns a DataFrame, one row per race."""
    R = M["rules"]
    df = df.sort_values(["jcd", "rno", "lane"]).reset_index(drop=True)
    why = eligible(df, R)
    keys = df.groupby(["jcd", "rno"], sort=False).size().reset_index()[["jcd", "rno"]]
    full = (df.groupby(["jcd", "rno"], sort=False)["lane"].transform("size") == 6) & (df.groupby(["jcd", "rno"], sort=False)["ex_time"].transform("count") == 6)
    d6 = df[full.values].reset_index(drop=True)
    out = keys.copy(); out["date"] = str(pd.Timestamp(df["date"].iloc[0]).date()); out["skip_reason"] = why
    for c in ("f1_buy", "f2_buy"): out[c] = False
    probs = None
    if len(d6):
        Ch = nn_probs(d6, kb, M); Cg = gbm_probs(d6, M); C = blend(Ch, Cg, R["model"]["w_hist"])
        dec, Wp, Qp = decide(C, R)
        k6 = d6.iloc[::6][["jcd", "rno"]].reset_index(drop=True)
        dd = pd.concat([k6, pd.DataFrame(dec)], axis=1)
        out = out.drop(columns=["f1_buy", "f2_buy"]).merge(dd, on=["jcd", "rno"], how="left")
        ok = out.skip_reason == ""
        for c in ("f1_buy", "f2_buy"): out[c] = out[c].fillna(False).astype(bool) & ok
        probs = (k6, C)
    cols = ["date", "jcd", "rno", "skip_reason", "f1_buy", "f1_K", "f1_tickets", "f1_yen", "f1_tickets_equal", "f1_yen_equal",
            "f2_buy", "f2_win_p", "f2_K2", "f2_win", "f2_quinella", "f2_yen", "f2_yen_equal"]
    out = out[[c for c in cols if c in out.columns]]
    return (out, probs) if return_probs else out
