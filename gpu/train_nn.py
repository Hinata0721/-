"""GPU version of production's nn_emb network (same inputs, same output form: 1st/2nd/3rd scores -> 120 trifecta probabilities).
Options (env): D, NL, HEADS, DROP, EPOCHS, PATIENCE, LR, BATCH, WD, SEEDS, MINRUNS (racer embedding threshold), TAG.
Early stopping on the validation period only; the test period is predicted once at the end and never used for any choice.
Saves work/lab_preds/preds_<TAG>.npz with C (120 probs) for the validation+test races, same keys as production's files."""
import json, os, sys, time, itertools
import numpy as np, torch, torch.nn as nn

ROOT = os.environ["YOSO_ROOT"]; W = os.path.join(ROOT, "work"); OUT = os.path.join(W, "lab_preds"); os.makedirs(OUT, exist_ok=True)
E = lambda k, d: type(d)(os.environ.get(k, d))
D, NL, HEADS, DROP = E("D", 64), E("NL", 3), E("HEADS", 4), E("DROP", 0.1)
EPOCHS, PATIENCE, LR, BATCH, WD = E("EPOCHS", 30), E("PATIENCE", 3), E("LR", 1e-3), E("BATCH", 512), E("WD", 1e-4)
DECAY, MINRUNS, FF = E("DECAY", 0.85), E("MINRUNS", 30), E("FF", 2)
LAM, TOPK, TAU = E("LAM", 0.0), E("TOPK", 13), E("TAU", 0.5)   # set-coverage loss: reward the actual 1-2-3 being inside the top TOPK
HIST, HN, HD, HL = E("HIST", 0), E("HN", 30), E("HD", 64), E("HL", 2)   # race-history encoder (HIST=1): last HN starts, width HD, HL layers
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1,2,3").split(",")]
TAG = os.environ.get("TAG", f"d{D}_l{NL}")
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
PERMS = np.array(list(itertools.permutations(range(6), 3)))
T0 = time.time()
def log(*a): print(f"{time.time()-T0:7.0f}s", *a, flush=True)

z = np.load(os.path.join(W, os.environ.get("DATA", "lab_data.npz")))
SAVE_DIR = os.environ.get("SAVE_DIR")   # final model: save each seed's weights (numpy) + input settings for the CPU predictor
Xf, num_idx, jcd, toban, y, part = z["Xf"], z["num_idx"], z["jcd"], z["toban"], z["y"], z["part"]
WF = os.environ.get("WF")   # walk-forward "valid_from,pred_from,pred_to": train before valid_from, early-stop on [valid_from, pred_from),
if WF:                      # predict [pred_from, pred_to]; later races are not used at all
    import pandas as _pd
    _d = _pd.to_datetime(z["date"].astype(str)); vf, pf, pt = (_pd.Timestamp(x) for x in WF.split(","))
    part = np.where(_d < vf, 0, np.where(_d < pf, 1, np.where(_d <= pt, 2, -1)))
# --- input preparation: identical to production (big_model2.nn_fit_predict) ---
X = Xf[:, :, num_idx].astype(np.float32); trm = part == 0
mu = np.nanmean(X[trm].reshape(-1, X.shape[2]), 0); sd = np.nanstd(X[trm].reshape(-1, X.shape[2]), 0) + 1e-6
miss = np.isnan(X).astype(np.float32)
X = np.nan_to_num((X - mu) / sd, nan=0.0).clip(-6, 6)
mcol = np.where(miss[trm].reshape(-1, X.shape[2]).mean(0) > 0.001)[0]
X = np.concatenate([X, miss[:, :, mcol]], 2).astype(np.float32)
tv, tc = np.unique(toban[trm].ravel(), return_counts=True); keep = tv[tc >= MINRUNS]
lut = {t: n + 1 for n, t in enumerate(keep)}
TB = np.vectorize(lambda t: lut.get(t, 0))(toban).astype(np.int64); nR = len(keep) + 1
Xt = torch.tensor(X, device=dev); Jt = torch.tensor(jcd, device=dev); Tt = torch.tensor(TB, device=dev)
Lt = torch.arange(6, device=dev).expand(len(X), 6); Yt = torch.tensor(np.maximum(y, 0), device=dev)
if HIST:
    zh = np.load(os.path.join(W, os.environ.get("HISTF", "lab_hist.npz")))
    St = torch.tensor(zh["S"].astype(np.float32), device=dev); Sday = torch.tensor(zh["sday"].astype(np.int64), device=dev)
    Sj = torch.tensor(zh["sjcd"], device=dev); Ht = torch.tensor(zh["hidx"][:, :, -HN:].astype(np.int64), device=dev)
    import pandas as _pd
    Tday = torch.tensor(((_pd.to_datetime(z["date"].astype(str)) - _pd.Timestamp("2000-01-01")).days).values.astype(np.int64), device=dev)
LUT = {tuple(p): n for n, p in enumerate(PERMS)}
CI = torch.tensor([LUT.get(tuple(r), 0) for r in np.maximum(y, 0)], device=dev)
lab = y[:, 0] >= 0; tri = np.where((part == 0) & lab)[0]; vai = np.where((part == 1) & lab)[0]
log(f"{TAG}: races {len(X)}, inputs {X.shape[2]}, racers {nR-1}, D{D} NL{NL} heads{HEADS} drop{DROP} lr{LR} batch{BATCH} seeds{SEEDS}")

class Net(nn.Module):
    def __init__(s, f, d=D):
        super().__init__()
        s.inp = nn.Sequential(nn.Linear(f, d), nn.GELU(), nn.Linear(d, d))
        s.lane = nn.Embedding(6, d); s.ven = nn.Embedding(25, d); s.rac = nn.Embedding(nR, d)
        nn.init.normal_(s.rac.weight, std=0.01)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, HEADS, FF * d, DROP, batch_first=True, activation="gelu"), NL,
                                      enable_nested_tensor=False)
        s.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        if HIST:
            s.h_in = nn.Linear(St.shape[1] + 2, HD); s.h_ven = nn.Embedding(25, HD); s.h_pos = nn.Embedding(HN + 1, HD)
            s.h_cls = nn.Parameter(torch.zeros(1, 1, HD))
            s.h_enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(HD, 4, 2 * HD, DROP, batch_first=True, activation="gelu"), HL,
                                            enable_nested_tensor=False)
            s.h_out = nn.Linear(HD, d)
    def hist(s, b):
        hb = Ht[b]; B = hb.shape[0]; ok = hb >= 0; hi = hb.clamp(min=0)          # (B,6,HN); only starts before the race day
        age = (Tday[b][:, None, None] - Sday[hi]).clamp(min=1).float().log1p()[..., None] / 6
        same = (Sj[hi] == Jt[b][:, None, None]).float()[..., None]
        e = s.h_in(torch.cat([St[hi], age, same], -1)) + s.h_ven(Sj[hi]) + s.h_pos.weight[1:][None, None]
        e = e.reshape(B * 6, HN, HD); ok = ok.reshape(B * 6, HN)
        e = torch.cat([s.h_cls.expand(B * 6, 1, HD) + s.h_pos.weight[:1][None], e], 1)
        pad = torch.cat([torch.zeros(B * 6, 1, dtype=torch.bool, device=dev), ~ok], 1)
        return s.h_out(s.h_enc(e, src_key_padding_mask=pad)[:, 0]).reshape(B, 6, -1)
    def forward(s, b):
        h = s.inp(Xt[b]) + s.lane(Lt[b]) + s.ven(Jt[b])[:, None, :] + s.rac(Tt[b])
        if HIST: h = h + s.hist(b)
        return s.head(s.enc(h))

NEG = -1e9
def nll(o, yy):
    b = torch.arange(len(yy), device=dev); s1, s2, s3 = o[..., 0], o[..., 1], o[..., 2]
    l1 = torch.log_softmax(s1, 1)[b, yy[:, 0]]
    m2 = torch.zeros_like(s2); m2[b, yy[:, 0]] = NEG
    l2 = torch.log_softmax(s2 + m2, 1)[b, yy[:, 1]]
    m3 = m2.clone(); m3[b, yy[:, 1]] = NEG
    l3 = torch.log_softmax(s3 + m3, 1)[b, yy[:, 2]]
    return -(l1 + l2 + l3)

I, J, K = (torch.tensor(PERMS[:, t], device=dev) for t in range(3)); AR = torch.arange(6, device=dev)
def combos(o):
    s1, s2, s3 = o[..., 0], o[..., 1], o[..., 2]
    L1 = torch.log_softmax(s1, 1)
    e2 = s2[:, None, :].expand(-1, 6, -1).clone(); e2[:, AR, AR] = NEG; L2 = torch.log_softmax(e2, 2)
    e3 = s3[:, None, None, :].expand(-1, 6, 6, -1).clone(); e3[:, AR, :, AR] = NEG; e3[:, :, AR, AR] = NEG
    L3 = torch.log_softmax(e3, 3)
    return L1[:, I] + L2[:, I, J] + L3[:, I, J, K]          # log probabilities

def run(idx, net, bs=8192):
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = torch.as_tensor(idx[s:s + bs], device=dev); yield b, net(b).float()

ev = np.where(part == 2)[0] if WF else np.where(part >= 1)[0]; allL = []; hist = {}
for sd_ in SEEDS:
    torch.manual_seed(sd_); rng = np.random.default_rng(sd_)
    net = Net(X.shape[2]).to(dev); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=WD)
    best, bstate, bad, h = 1e9, None, 0, []
    for ep in range(EPOCHS):
        net.train(); perm = torch.as_tensor(rng.permutation(tri), device=dev)
        for s in range(0, len(perm), BATCH):
            b = perm[s:s + BATCH]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(b)
            loss = nll(o.float(), Yt[b]).mean()
            if LAM > 0:                                   # margin of the actual order over the TOPK-th best order (log-prob scale)
                Lc = combos(o.float()); kth = Lc.topk(TOPK + 1, 1).values[:, TOPK - 1:TOPK + 1].mean(1)
                act = Lc.gather(1, CI[b][:, None])[:, 0]
                loss = loss + LAM * nn.functional.softplus((kth - act) / TAU).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        v = sum(nll(o, Yt[b]).sum().item() for b, o in run(vai, net)) / len(vai); h.append(round(v, 5))
        if v < best - 1e-4: best, bstate, bad = v, {k: t.detach().clone() for k, t in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE: break
        for g in opt.param_groups: g["lr"] *= DECAY
    net.load_state_dict(bstate); net.eval()
    if SAVE_DIR:
        os.makedirs(SAVE_DIR, exist_ok=True)
        np.savez_compressed(os.path.join(SAVE_DIR, f"nn_seed{sd_}.npz"), **{k: t.float().cpu().numpy() for k, t in bstate.items()})
    allL.append(torch.cat([combos(o) for _, o in run(ev, net)]).cpu().numpy())
    hist[sd_] = h; log(f"seed {sd_}: best valid -LL {best:.4f} after {len(h)} epochs")
if SAVE_DIR:
    json.dump(dict(fx=[str(f) for f in z["fx"]], num_idx=z["num_idx"].tolist(), mu=mu.tolist(), sd=sd.tolist(), mcol=mcol.tolist(), keep=[int(t) for t in keep],
                   D=D, NL=NL, HEADS=HEADS, FF=FF, HN=HN, HD=HD, HL=HL, hist_heads=4, seeds=SEEDS, n_hist_feat=int(St.shape[1]) if HIST else 0),
              open(os.path.join(SAVE_DIR, "nn_meta.json"), "w"))
L = np.mean(allL, 0); C = np.exp(L - L.max(1, keepdims=True)); C /= C.sum(1, keepdims=True)
np.savez_compressed(os.path.join(OUT, f"preds_{TAG}.npz"), C=C.astype(np.float32), date=z["date"][ev], jcd=z["jcd_r"][ev], rno=z["rno"][ev])
json.dump(dict(tag=TAG, WF=WF, LAM=LAM, TOPK=TOPK, TAU=TAU, HIST=HIST, HN=HN, HD=HD, HL=HL, D=D, NL=NL, HEADS=HEADS, DROP=DROP, LR=LR, BATCH=BATCH, WD=WD, MINRUNS=MINRUNS, FF=FF, seeds=SEEDS, hist=hist,
               minutes=round((time.time() - T0) / 60, 1)), open(os.path.join(OUT, f"run_{TAG}.json"), "w"), indent=1)
log("saved", TAG)
