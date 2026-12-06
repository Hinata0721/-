"""Triplet-specific learned correction to current/experimental forecasts on chronological data."""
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
from ensemble_trifecta_study import component_predictions, gate_inputs
from joint_trifecta_study import SAME_RACES, daily18, pool, prepare, softmax

BOAT_COLUMNS=("lane","rc_win","rc_top3","rt_f","ex_diff","nat_win","ser_pts")
LEVELS=(0., .20, .40, .70, 1.)


def design(p, boat):
    """Features for each full ordered triplet, using observed inputs only."""
    q=np.log(np.clip(p,1e-8,1)).transpose(0,2,1)
    q=np.clip((q+5.)/3.,-4,4)
    role=boat[:,bt.PERMS,:].reshape(len(p),120,-1)
    context=gate_inputs(p).astype(np.float32)
    context=np.broadcast_to(context[:,None,:],(len(p),120,context.shape[1]))
    return np.concatenate((q,role,context),axis=2).astype(np.float32)


class TripletCorrection(nn.Module):
    def __init__(self,n_features):
        super().__init__()
        self.scorer=nn.Sequential(nn.Linear(n_features,32),nn.LayerNorm(32),nn.SiLU(),
                                  nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def correction(self, features):
        delta=self.scorer(features).squeeze(-1)
        return delta-delta.mean(dim=1,keepdim=True)


def fit_ranker(design_x, p0, labels, train, stop, epochs=10):
    if not train.any() or not stop.any():
        raise ValueError("Cannot fit and stop ranker on empty time blocks")
    torch.manual_seed(20261206)
    rng=np.random.default_rng(20261206)
    x=torch.from_numpy(design_x)
    prior=torch.from_numpy(np.log(np.clip(p0,1e-8,1)))
    y=torch.from_numpy(labels.astype(np.int64))
    tr, va=np.flatnonzero(train),np.flatnonzero(stop)
    model=TripletCorrection(x.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    best,best_ep,state=np.inf,0,None
    batch=320
    for ep in range(1,epochs+1):
        model.train()
        for rows in np.array_split(rng.permutation(tr),(len(tr)+batch-1)//batch):
            d=model.correction(x[rows])
            z=prior[rows]+d
            target=y[rows,None]
            rank_gap=z.scatter(1,target,-torch.inf).topk(13,dim=1).values[:,-1:] - z.gather(1,target)
            loss=F.cross_entropy(z,y[rows])+.15*F.softplus(rank_gap/.5).mean()+.03*d.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        model.eval()
        with torch.inference_mode():
            v=sum(float(F.cross_entropy(prior[r]+model.correction(x[r]),y[r],reduction="sum"))
                  for r in np.array_split(va,(len(va)+batch-1)//batch))/len(va)
        print(f"ranker epoch {ep}: stop-block NLL {v:.5f}",flush=True)
        if v<best-1e-4:
            best,best_ep,state=v,ep,deepcopy(model.state_dict())
        elif ep-best_ep>=3:
            break
    if state is None:
        raise RuntimeError("No finite stopping loss")
    model.load_state_dict(state)
    with torch.inference_mode():
        delta=np.concatenate([model.correction(r).numpy() for r in x.split(batch)])
    return delta,dict(epoch=best_ep,stop_nll=best,train=len(tr),stop=len(va))


def apply_delta(p, delta, scale):
    return p if scale==0 else softmax(np.log(np.clip(p,1e-8,1))+scale*delta)


def calibration(races, labels, base, delta, days):
    rows=[]
    for s in LEVELS:
        q=apply_delta(base,delta,s)
        top,conf,stakes=bt.tickets(q)
        selected=bt.top_by_day(races.date.reset_index(drop=True),conf)
        rows.append(dict(scale=s,**bt.summary(races,labels,top,stakes,selected,days)))
    best=max((r for r in rows if r["roi"]>=rows[0]["roi"]),
             key=lambda r:(r["hit_rate"],r["roi"],-r["scale"]))
    return best["scale"],rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("features","reference-dir","sequential-dir","joint-dir","output"):
        ap.add_argument("--"+n,type=Path,required=True)
    ap.add_argument("--manifest",type=Path,default=Path(__file__).with_name("conditional_reference.json"))
    ap.add_argument("--threads",type=int,default=3)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    manifest=json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    outfile=args.output/"summary.json"
    races,raw,racers,_,labels,feats=bt.load_features(args.features)
    col_idx=[feats.index(c) for c in BOAT_COLUMNS]
    report={"folds":{},"boat_features":BOAT_COLUMNS,"seed":20261206}
    names=("current_mix","ranker_full","ranker_validation")
    for fold in bt.FOLDS:
        ix,dates,ref,v,t=prepare(races,labels,manifest,args.reference_dir,fold)
        earlier=np.flatnonzero((races.date<v).to_numpy() & (labels>=0))
        x,mean,std=bt.preprocess(raw,earlier,feats)
        ids,roster=bt.racer_ids(racers,earlier)
        seq,direct=component_predictions(x,ids,earlier,mean,std,roster,ix,fold,args.sequential_dir,args.joint_dir)
        engineered=design(np.stack((ref,seq,direct),axis=1),x[ix][:,:,col_idx])
        size=(t-v).days
        stop=v+pd.Timedelta(days=int(.60*size))
        cal=v+pd.Timedelta(days=int(.80*size))
        y=labels[ix]
        delta,fit=fit_ranker(engineered,ref,y,(dates.date<stop).to_numpy(),
                             dates.date.between(stop,cal,inclusive="left").to_numpy())
        cm=dates.date.between(cal,t,inclusive="left").to_numpy()
        s, grid=calibration(dates.loc[cm].reset_index(drop=True),y[cm],ref[cm],delta[cm],(t-cal).days)
        holdout=np.flatnonzero(dates.date.ge(t).to_numpy())
        selection=holdout[daily18(dates.date.iloc[holdout],ref[holdout])]
        days=(pd.Timestamp(bt.FOLDS[fold][-1])-t).days+1
        models={}
        for name,p in zip(names,(ref,apply_delta(ref,delta,1),apply_delta(ref,delta,s))):
            top,_,stakes=bt.tickets(p)
            models[name]=bt.evaluate(dates,y,p,fold)
            models[name][SAME_RACES]=bt.summary(dates,y,top,stakes,selection,days)
        report["folds"][fold]=dict(training=fit,stop_start=str(stop.date()),calibration_start=str(cal.date()),
                                   scale=s,calibration_grid=grid,models=models)
        outfile.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
        print(f"{fold}: selected residual scale {s}",flush=True)
    report["pooled"]=pool(report["folds"],names)
    outfile.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
