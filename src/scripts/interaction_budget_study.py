"""Offline study of training length and independent seeds for PR #9's ranker."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import conditional_backtest as bt
from interaction_ranking_study import InteractionPL, blend, choose_weight, paired_days, paired_interval
from joint_trifecta_study import MODE, SAME_RACES, daily18
from scenario_trifecta_study import NOV_END, NOV_FROM, evaluate_november

SEEDS = (206, 131, 947)
FOLD = "main"


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)


def prepare(features, reference, manifest, cache, fold=FOLD):
    v,t,end = map(pd.Timestamp,bt.FOLDS[fold])
    mid = v+(t-v)//2
    all_end = pd.Timestamp(NOV_END) if fold==FOLD else end
    races, raw, racers, _, y, fields = bt.load_features(features,end=str(all_end.date()))
    train = np.flatnonzero(races.date.lt(v).to_numpy() & (y>=0))
    valid = np.flatnonzero(races.date.between(v,mid,inclusive="left").to_numpy() & (y>=0))
    candidates = np.flatnonzero(races.date.between(v,all_end).to_numpy() & (y>=0)
                                & races.wind.between(0,4).to_numpy() & races.tri_pay.gt(0).to_numpy())
    baseline,ok = bt.load_reference(races.iloc[candidates],reference/fold,json.loads(manifest.read_text())[fold])
    scored = candidates[ok]
    if not all(map(len,(train,valid,scored))):
        raise ValueError("No eligible rows for a required split")
    x,_,_ = bt.preprocess(raw,train,fields)
    ids,_ = bt.racer_ids(racers,train)
    cache.mkdir(parents=True,exist_ok=False)
    for name,vv in dict(x=x,ids=ids,y=y.astype(np.int64),train=train,valid=valid,scored=scored,
                        baseline=baseline[ok]).items():
        np.save(cache/f"{name}.npy",vv,allow_pickle=False)
    scored_races = races.iloc[scored].reset_index(drop=True)
    scored_races.to_parquet(cache/"scored.parquet",index=False)
    save_json(cache/"splits.json",dict(fold=fold,start=bt.START,train_last=str(races.date.iloc[train].max().date()),
              validation_start=str(v.date()),stop_until_exclusive=str(mid.date()),test_start=str(t.date()),
              test_end=str(end.date()),end=str(all_end.date()),train=len(train),stop=len(valid),
              eligible_count=len(candidates),common_count=len(scored)))


def archived_nn(cache, reference, manifest, count):
    fold = json.loads((cache/"splits.json").read_text())["fold"]
    config = json.loads(manifest.read_text())[fold]
    selected = config["nn"][:count]
    if len(selected) != count:
        raise ValueError("Not enough archived NN runs")
    r = pd.read_parquet(cache/"scored.parquet")
    all_p = []
    for entry in selected:
        p, mask = bt.load_reference(r,reference/fold,{"nn":[entry],"gbm":[entry]})
        if not mask.all():
            raise ValueError("Missing reference rows for the NN-only comparator")
        all_p.append(p)
    np.save(cache/f"baseline_nn{count}.npy",np.mean(all_p,axis=0),allow_pickle=False)
    if count==10:
        geo, mask = bt.load_reference(r,reference/fold,{"nn":selected,"gbm":selected})
        if not mask.all():
            raise ValueError("Missing reference rows for the geometric NN-only comparator")
        np.save(cache/"baseline_nn10_geometric.npy",geo,allow_pickle=False)
    save_json(cache/f"baseline_nn{count}.json",dict(archives=[e[0] for e in selected],
              aggregation="arithmetic_mean",matches=len(r)))


def update_checkpoint(states, cap, loss, epoch, state, keep=True):
    if keep and (cap not in states or loss < states[cap][0] - 1e-4):
        states[cap] = (loss,epoch,deepcopy(state))


def train(cache, output, seed, epochs=30, short=12):
    if not 1<=short<=epochs:
        raise ValueError("Invalid epoch budget")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x,ids,y,ix,valid,scored = [np.load(cache/f"{n}.npy",mmap_mode="r")
                              for n in ("x","ids","y","train","valid","scored")]
    model = InteractionPL(x.shape[-1],int(ids.max())+1)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.012)
    checkpoints = {}
    history = []
    checkpoint_file = output/f"seed_{seed}.checkpoint.pt"
    checkpoint_key = [seed,epochs,short,hashlib.sha256((cache/"splits.json").read_bytes()).hexdigest()] if (cache/"splits.json").exists() else [seed,epochs,short]
    if checkpoint_file.exists():
        saved = torch.load(checkpoint_file,map_location="cpu",weights_only=True)
        if saved["key"]!=checkpoint_key:
            raise ValueError("Checkpoint does not match split and training arguments")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        rng.bit_generator.state = saved["numpy_rng"]
        checkpoints,history = saved["best"],saved["history"]
    def batches(rows):
        return np.array_split(rows,(len(rows)+511)//512)
    def inputs(rows):
        return tuple(torch.from_numpy(a[rows]) for a in (x,ids,y))
    for epoch in range(len(history)+1,epochs+1):
        model.train()
        for rows in batches(rng.permutation(ix)):
            xx, ii, yy = inputs(rows)
            loss = -model(xx,ii,yy).squeeze(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
        model.eval()
        with torch.inference_mode():
            ll = -sum(float(model(*inputs(i)).sum()) for i in batches(valid))/len(valid)
        if not np.isfinite(ll):
            raise ValueError("Invalid validation loss")
        history.append(ll)
        for limit,key in ((short,"short"),(epochs,"long")):
            update_checkpoint(checkpoints,key,ll,epoch,model.state_dict(),epoch<=limit)
        tmp = checkpoint_file.with_suffix(".tmp")
        torch.save(dict(key=checkpoint_key,model=model.state_dict(),optimizer=opt.state_dict(),
                        torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state,
                        best=checkpoints,history=history),tmp)
        tmp.replace(checkpoint_file)
        print(f"seed {seed}, epoch {epoch}: {ll:.6f}, best epoch {checkpoints['long'][1]}",flush=True)
    pred = {}
    for k,(ll,ep,state) in checkpoints.items():
        model.load_state_dict(state)
        model.eval()
        with torch.inference_mode():
            p = np.concatenate([model(*inputs(i)[:2]).exp().numpy() for i in batches(scored)])
        pred[k] = p
    np.savez_compressed(output/f"seed_{seed}.npz",**pred)
    save_json(output/f"seed_{seed}.json",dict(seed=seed,epochs_run=epochs,short_budget=short,
       stop_nll_curve=history,best={k:dict(nll=v[0],epoch=v[1]) for k,v in checkpoints.items()}))
    checkpoint_file.unlink(missing_ok=True)


def summarize(cache, output, seeds, filename="summary.json"):
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError("Seeds must be specified and distinct")
    info = json.loads((cache/"splits.json").read_text())
    fold = info["fold"]
    r = pd.read_parquet(cache/"scored.parquet")
    y = np.load(cache/"y.npy",mmap_mode="r")[np.load(cache/"scored.npy")]
    base = np.load(cache/"baseline.npy")
    models = {"incumbent":base}
    control = cache/"baseline_nn3.json"
    if control.exists():
        models["archived_nn3"] = np.load(cache/"baseline_nn3.npy")
    control10 = cache/"baseline_nn10.json"
    if len(seeds)>=10 and control10.exists():
        models["archived_nn10"] = np.load(cache/"baseline_nn10.npy")
        geometric = cache/"baseline_nn10_geometric.npy"
        if geometric.exists():
            models["archived_nn10_geometric"] = np.load(geometric)
    runs = []
    short,long = [],[]
    for seed in seeds:
        with np.load(output/f"seed_{seed}.npz",allow_pickle=False) as data:
            p = data["short"]; q = data["long"]
        models[f"short_{seed}"] = p
        models[f"long_{seed}"] = q
        short.append(p); long.append(q)
        runs.append(json.loads((output/f"seed_{seed}.json").read_text()))
    models["short_mean"] = np.mean(short,axis=0)
    models["long_mean"] = np.mean(long,axis=0)
    mid,t,end = map(pd.Timestamp,(info["stop_until_exclusive"],info["test_start"],info["test_end"]))
    cal = r.date.between(mid,t,inclusive="left").to_numpy()
    w,grid = choose_weight(r.loc[cal].reset_index(drop=True),y[cal],base[cal],models["long_mean"][cal],(t-mid).days)
    models["blend"] = blend(base,models["long_mean"],w)
    rc = r.loc[cal].reset_index(drop=True)
    calibration_metrics = {}
    for name in ("incumbent","short_mean","long_mean"):
        q = models[name][cal]
        top,_,stake = bt.tickets(q)
        calibration_metrics[name] = bt.summary(rc,y[cal],top,stake,daily18(rc.date,q),(t-mid).days)
    short_eval,long_eval,base_eval = [calibration_metrics[k] for k in ("short_mean","long_mean","incumbent")]
    dh,dr = (long_eval[k]-short_eval[k] for k in ("hit_rate","roi"))
    competitive = long_eval["hit_rate"]>=base_eval["hit_rate"]-.01 and long_eval["roi"]>=base_eval["roi"]-.005
    expand = (max(dh,dr)>=.005 and min(dh,dr)>=-.005) or competitive
    test = r.date.between(t,end).to_numpy()
    upto = r.date.le(end).to_numpy()
    rr = r.loc[test].reset_index(drop=True)
    fixed = daily18(rr.date,base[test])
    metrics = {}
    for name, probs in models.items():
        entry = bt.evaluate(r.loc[upto].reset_index(drop=True),y[upto],probs[upto],fold)
        top,_,stake = bt.tickets(probs[test])
        entry[SAME_RACES] = bt.summary(rr,y[test],top,stake,fixed,(end-t).days+1)
        metrics[name] = entry
    late = r.date.ge(NOV_FROM).to_numpy()
    report = dict(split=info,seeds=list(seeds),training=runs,main_test=metrics,
                  weights=dict(new_model=w,calibration=grid),calibration_metrics=calibration_metrics,
                  expand_budget=bool(expand),paired={
          key:paired_interval(paired_days(rr,y[test],base[test],models[n][test]))
          for key,n in (("long_vs_incumbent","long_mean"),("blend_vs_incumbent","blend"))})
    if control.exists():
        report["archived_nn3"] = json.loads(control.read_text())
    if "archived_nn10" in models:
        report["archived_nn10"] = json.loads(control10.read_text())
    if late.any():
        report["later_holdout"] = evaluate_november(r.loc[late].reset_index(drop=True),y[late],base[late],
                                                       {n:q[late] for n,q in models.items()})
    save_json(output/filename,report)
    for name in ("incumbent",f"short_{seeds[0]}","short_mean","long_mean","blend"):
        print(name,metrics[name][MODE],flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_subparsers(dest="mode",required=True)
    p = modes.add_parser("prepare")
    for arg in ("features","reference","cache"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=Path(__file__).with_name("conditional_reference.json"))
    p.add_argument("--fold",choices=bt.FOLDS,default=FOLD)
    c = modes.add_parser("reference-nn")
    for arg in ("reference","cache"):
        c.add_argument("--"+arg,type=Path,required=True)
    c.add_argument("--manifest",type=Path,default=Path(__file__).with_name("conditional_reference.json"))
    c.add_argument("--count",type=int,choices=(3,10),default=3)
    tr = modes.add_parser("train")
    su = modes.add_parser("report")
    for p in (tr,su):
        p.add_argument("--cache",type=Path,required=True)
        p.add_argument("--output",type=Path,required=True)
    tr.add_argument("--threads",type=int,default=3)
    tr.add_argument("--seed",type=int,required=True)
    tr.add_argument("--epochs",type=int,default=30)
    tr.add_argument("--short",type=int,default=12)
    su.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    su.add_argument("--filename",default="summary.json")
    a = ap.parse_args()
    if a.mode=="prepare":
        prepare(a.features,a.reference,a.manifest,a.cache,a.fold)
    elif a.mode=="reference-nn":
        archived_nn(a.cache,a.reference,a.manifest,a.count)
    elif a.mode=="train":
        a.output.mkdir(parents=True,exist_ok=True)
        torch.set_num_threads(a.threads)
        train(a.cache,a.output,a.seed,a.epochs,a.short)
    else:
        summarize(a.cache,a.output,a.seeds,a.filename)


if __name__=="__main__":
    main()
