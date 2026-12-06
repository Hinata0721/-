"""Offline contextual mixture of exact Plackett–Luce distributions."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import conditional_backtest as bt
from joint_trifecta_study import MODE, SAME_RACES, daily18
from scenario_trifecta_study import NOV_END, NOV_FROM, evaluate_november


def pl_logp(scores, weights, triplets):
    """Exact ordered-prefix probabilities; scores [race, scenario, runner]."""
    scale = scores.amax(dim=-1, keepdim=True)
    strength = (scores - scale).clamp(min=-16).exp()
    total = strength.sum(dim=-1, keepdim=True)
    if triplets.ndim == 2:
        a, b, c = (t[None, None, :].expand(scores.shape[0], scores.shape[1], -1) for t in triplets.T)
    else:
        a, b, c = (t[:, None, :].expand(-1, scores.shape[1], -1) for t in triplets.unbind(dim=-1))
    s1, s2, s3 = (strength.gather(-1, i) for i in (a, b, c))
    # Directly sum remaining intensities (rather than subtracting potentially equal floats).
    lanes = torch.arange(6, device=scores.device)
    mask1 = lanes != a.unsqueeze(-1)
    mask2 = mask1 & (lanes != b.unsqueeze(-1))
    remaining = strength.unsqueeze(-2)
    d2 = (remaining * mask1).sum(-1)
    d3 = (remaining * mask2).sum(-1)
    terms = s1.log() + s2.log() + s3.log() - total.log() - d2.log() - d3.log()
    return torch.logsumexp(terms + weights.log_softmax(dim=1).unsqueeze(-1), dim=1)


class InteractionPL(nn.Module):
    def __init__(self, inputs, roster, components=4, width=32):
        super().__init__()
        self.racer = nn.Embedding(roster, 8, padding_idx=0)
        self.encode = nn.Sequential(nn.Linear(inputs + 8, width), nn.LayerNorm(width), nn.SiLU())
        self.attend = nn.MultiheadAttention(width, 4, dropout=.05, batch_first=True)
        self.context = nn.LayerNorm(width)
        self.score = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Dropout(.08),
                                   nn.Linear(width, components))
        self.mixture = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, components))
        self.register_buffer("perms", torch.as_tensor(bt.PERMS.copy(), dtype=torch.long))

    def forward(self, x, ids, y=None):
        h = self.encode(torch.cat((x, self.racer(ids)), dim=-1))
        attention = self.attend(h, h, h, need_weights=False)[0]
        h = self.context(h + attention)
        pooled = h.mean(dim=1)
        scores = self.score(torch.cat((h, pooled[:, None, :].expand_as(h)), dim=-1)).transpose(1, 2)
        triplets = self.perms if y is None else self.perms[y].unsqueeze(1)
        return pl_logp(scores, self.mixture(pooled), triplets)


def train_model(x, ids, labels, tr, va, scored, epochs=12, seed=206):
    if not len(tr) or not len(va) or not len(scored):
        raise ValueError("Empty train, stop, or scoring period")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = InteractionPL(x.shape[-1], int(ids.max()) + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.012)
    x, ids, y = map(torch.from_numpy, (x, ids, labels.astype(np.int64)))
    def batches(ix):
        return np.array_split(ix, (len(ix) + 511)//512)
    best, chosen, state = np.inf, 0, None
    for ep in range(1, epochs + 1):
        model.train()
        for i in batches(rng.permutation(tr)):
            likelihood = model(x[i], ids[i], y[i]).squeeze(-1)
            loss = -likelihood.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            opt.step()
        model.eval()
        with torch.inference_mode():
            loss = sum(-float(model(x[i], ids[i], y[i]).sum()) for i in batches(va)) / len(va)
        print(f"epoch {ep}: stop NLL={loss:.6f}", flush=True)
        if loss < best - 1e-4:
            best, chosen, state = loss, ep, deepcopy(model.state_dict())
        elif ep - chosen >= 3:
            break
    if state is None:
        raise ValueError("No finite epoch")
    model.load_state_dict(state)
    with torch.inference_mode():
        p = np.concatenate([model(x[i], ids[i]).exp().numpy() for i in batches(scored)])
    return p, dict(train=len(tr), stop=len(va), epoch=chosen, stop_nll=best)


def blend(base, new, w):
    return (1.-w) * base + w * new


def choose_weight(races, y, base, new, days):
    rows = []
    for w in (0., .1, .25, .5, .75, 1.):
        q = blend(base, new, w)
        top, _, stake = bt.tickets(q)
        out = bt.summary(races, y, top, stake, daily18(races.date, q), days)
        rows.append(dict(weight=w, **out))
    winner = max((r for r in rows if r["roi"] >= rows[0]["roi"]),
                 key=lambda r: (r["hit_rate"], r["roi"], -r["weight"]))
    return winner["weight"], rows


def paired_days(races, y, base, other):
    """Compare predictions on the same 18 incumbent-selected races per day."""
    ix = daily18(races.date, base)
    pay = races.tri_pay.to_numpy()[ix]
    data = {}
    for name, p in (("baseline", base), ("candidate", other)):
        top, _, cost = bt.tickets(p[ix])
        hit = top == y[ix, None]
        data[f"{name}_hit"] = hit.any(1).astype(int)
        data[f"{name}_cost"] = cost.sum(1)
        data[f"{name}_pay"] = pay * (hit*cost/100).sum(1)
    data["n"] = np.ones(len(ix), dtype=int)
    return pd.DataFrame(data).groupby(races.date.iloc[ix].to_numpy()).sum()


def paired_interval(table, seed=1024):
    keys = list(table.columns)
    a = table.to_numpy()
    rng = np.random.default_rng(seed)
    sampled = a[rng.integers(0, len(a), size=(3000, len(a)))].sum(axis=1)
    def deltas(matrix):
        p = {k: matrix[..., i] for i,k in enumerate(keys)}
        return np.stack(((p["candidate_hit"]-p["baseline_hit"])/p["n"],
                        p["candidate_pay"]/p["candidate_cost"]-p["baseline_pay"]/p["baseline_cost"]), axis=-1)
    d = deltas(sampled)
    return dict(point=deltas(a.sum(0)).tolist(), interval=np.quantile(d,[.025,.975],axis=0).T.tolist(),
                count=len(a), measures=["hit_rate","roi"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("features", "reference-dir", "output"):
        ap.add_argument("--"+arg, type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=Path(__file__).with_name("conditional_reference.json"))
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    refs = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "summary.json"
    races, raw, racer, _, labels, fields = bt.load_features(args.features, end=NOV_END)
    report, all_days = dict(folds={}, fields=fields, components=4), []
    names = ("incumbent","interaction_pl","mix_validation")
    for f, span in bt.FOLDS.items():
        v,t,end = map(pd.Timestamp, span)
        ext = pd.Timestamp(NOV_END) if f == "main" else end
        before = np.flatnonzero((races.date<v).to_numpy() & (labels>=0))
        mid = v+(t-v)//2
        stop = np.flatnonzero(races.date.between(v,mid,inclusive="left").to_numpy() & (labels>=0))
        pool = np.flatnonzero(races.date.between(v,ext).to_numpy() & races.wind.between(0,4).to_numpy()
                              & (labels>=0) & races.tri_pay.gt(0).to_numpy())
        ref, match = bt.load_reference(races.iloc[pool],args.reference_dir/f,refs[f])
        ix, base = pool[match], ref[match]
        r, y = races.iloc[ix].reset_index(drop=True), labels[ix]
        x, _, _ = bt.preprocess(raw, before, fields)
        ids, _ = bt.racer_ids(racer, before)
        print(f"fold {f}: {len(before)} train / {len(stop)} stop", flush=True)
        p, fit = train_model(x,ids,labels,before,stop,ix,epochs=args.epochs)
        del x
        cal = r.date.between(mid,t,inclusive="left").to_numpy()
        w, grid = choose_weight(r.loc[cal].reset_index(drop=True),y[cal],base[cal],p[cal],(t-mid).days)
        mixed = blend(base,p,w)
        pred = dict(zip(names,(base,p,mixed)))
        standard = r.date.le(end).to_numpy()
        held = r.date.between(t,end).to_numpy()
        rr = r.loc[held].reset_index(drop=True)
        same = daily18(rr.date,base[held])
        results = {}
        for name, q in pred.items():
            result = bt.evaluate(r.loc[standard].reset_index(drop=True),y[standard],q[standard],f)
            top, _, stakes = bt.tickets(q[held])
            result[SAME_RACES] = bt.summary(rr,y[held],top,stakes,same,(end-t).days+1)
            results[name] = result
        all_days.append(paired_days(rr,y[held],base[held],mixed[held]))
        report["folds"][f] = dict(training=fit, weight=w, calibration=grid, results=results,
                                 common_count=len(ix), eligible_count=len(pool))
        if f == "main":
            late = r.date.ge(NOV_FROM).to_numpy()
            report["later_holdout"] = evaluate_november(r.loc[late].reset_index(drop=True),y[late],base[late],
                                                        {n:p[late] for n,p in pred.items()})
        output.write_text(json.dumps(report,indent=2)+"\n")
    report["paired_mix_baseline"] = paired_interval(pd.concat(all_days))
    report["pooled"] = {}
    for name in names:
        report["pooled"][name] = {}
        for mode in (MODE,SAME_RACES,"validation_cutoff"):
            rows = [f["results"][name][mode] for f in report["folds"].values()]
            report["pooled"][name][mode] = bt.pack(*(sum(m[k] for m in rows)
                                                      for k in ("n","hits","spent","payout","days")))
    output.write_text(json.dumps(report,indent=2)+"\n")
    print(report["pooled"],flush=True)


if __name__ == "__main__":
    main()
