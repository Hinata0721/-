"""Offline paired checkpoint selection: negative likelihood versus 13-ticket gains."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp, softmax

from deadline_policy_study import (COMBOS, LATER, SPANS, all_races, day_ledger, make_progress,
                                   outcome, pack, paired_interval, replay, report, tickets)
from prefix_recovery_study import LANES, evaluate_pair, source_matrices, split

EPOCHS=14
BATCH=224


def features(p,n,g):
    def lp(x):
        z=np.log(np.maximum(x,1e-10))
        return np.clip((z+4.)*.3,-5,2)
    cond=list(map(split,(p,n,g)))
    mats=[lp(p),lp(n)-lp(g)]
    for k, repeats in ((0,20),(1,4),(2,1)):
        logs=[np.repeat(lp(x[k].reshape(len(p),-1)),repeats,axis=1) for x in cond]
        mats.extend((logs[0],logs[1]-logs[2]))
    mass=np.sort(p,axis=1)[:,-13:].sum(1,keepdims=True)
    shape=p.shape
    mats.extend((np.broadcast_to(mass,shape),mats[1]*mass))
    for k in range(3):
        mats.extend((np.broadcast_to((LANES[:,k]-2.5)/2.5,shape),
                     np.broadcast_to((LANES[:,k]==0).astype(np.float32),shape)))
    return np.stack(mats,axis=2).astype(np.float32)


def score_grad(z, y, w=.15, scale=.5):
    """Stable gradient of CE and smooth gap to the 13th non-target score."""
    a=np.arange(len(y))
    chosen=z[a,y]
    h=softmax(z,axis=1)
    h[a,y]-=1.
    other=z.copy()
    other[a,y]=-np.inf
    k=np.argpartition(other,-13,axis=1)[:,-13]
    gap=(z[a,k]-chosen)/scale
    dx=(w/scale)*expit(gap)
    h[a,k]+=dx
    h[a,y]-=dx
    loss=np.mean(logsumexp(z,axis=1)-chosen+w*np.logaddexp(0,gap))
    return loss,h/len(y)


def init(d,rng):
    return [rng.normal(0,.23,size=(d,16)).astype(np.float32),
            np.zeros(16,np.float32),np.zeros(16,np.float32)]


def forward(x,par):
    a,b,w=par
    shape=x.shape[:2]
    h=np.tanh(x.reshape(-1,x.shape[-1])@a+b)
    d=(h@w).reshape(shape)
    return h,d


def step(x,lp,y,params):
    h,d=forward(x,params)
    _,grad=score_grad(lp+d,y)
    grad=(grad+.04*d/d.size).ravel()
    dh=(grad[:,None]*params[-1][None,:])*(1-h*h)
    return [x.reshape(-1,x.shape[-1]).T@dh,dh.sum(0),h.T@grad]


def argchoices(history,reference):
    target=min(history,key=lambda a:(a["nll"],a["epoch"]))["epoch"]
    admissible=[a for a in history if a["metrics"]["roi"]>=reference["roi"]
                and a["metrics"]["hits"]>=reference["hits"]]
    best=max(admissible,key=lambda a:(a["metrics"]["hits"],a["metrics"]["roi"],-a["epoch"]))["epoch"] if admissible else 0
    return target,best


def predict(x,lp,params,ids):
    return np.concatenate([softmax(lp[ix]+forward(x[ix],params)[1],axis=1)
                           for ix in np.array_split(ids,(len(ids)+BATCH-1)//BATCH)])


def model_experiment(r,p,n,g,span,frozen,fold,epochs=EPOCHS):
    v,t,end=map(pd.Timestamp,span)
    cut=pd.Timestamp(frozen["selection_start"])
    train=r.date.lt(cut).to_numpy()
    val=r.date.between(cut,t,inclusive="left").to_numpy()
    test=r.date.between(t,end).to_numpy()
    late=r.date.gt(end).to_numpy() if fold=="main" else np.zeros(len(r),bool)
    y=pd.Categorical(r.tri,categories=COMBOS).codes
    date=r.date.to_numpy()
    pay=r.tri_pay.to_numpy()
    base,ps,units=tickets(p)
    conf=ps.sum(1)
    opts={k:frozen["policies"]["deadline_paced"][k] for k in ("threshold","pace","late")}
    pace=make_progress(r.loc[train],r)
    def select(mask):
        return replay(conf[mask],date[mask],pace[mask],**opts)
    calrows=select(val)
    days=(t-cut).days
    ref=report(calrows,*outcome(base[val],units[val],y[val],pay[val]),days)
    x=features(p,n,g)
    lp=np.log(np.maximum(p,1e-10))
    rng=np.random.default_rng(1114)
    par=init(x.shape[-1],rng)
    mm=[np.zeros_like(a) for a in par]
    vv=[np.zeros_like(a) for a in par]
    tr=np.flatnonzero(train)
    va=np.flatnonzero(val)
    history=[]
    saved={}
    k=0
    for e in range(1,epochs+1):
        for ix in np.array_split(rng.permutation(tr),(len(tr)+BATCH-1)//BATCH):
            k+=1
            grads=step(x[ix],lp[ix],y[ix],par)
            for b,gr in enumerate(grads):
                mm[b]=.9*mm[b]+.1*gr
                vv[b]=.999*vv[b]+.001*gr**2
                par[b]-=.0012*(mm[b]/(1-.9**k))/(np.sqrt(vv[b]/(1-.999**k))+1e-8)
        pv=predict(x,lp,par,va)
        loss=float(-np.log(np.maximum(pv[np.arange(len(va)),y[va]],1e-10)).mean())
        h,o,c=outcome(tickets(pv)[0],units[val],y[val],pay[val])
        history.append(dict(epoch=e,nll=loss,metrics=report(calrows,h,o,c,days)))
        saved[e]=[a.copy() for a in par]
    nll,boundary=argchoices(history,ref)
    results={}
    for label,mask,days in (("primary",test,(end-t).days+1),
                             ("later",late,(pd.Timestamp(LATER)-end).days)):
        if not mask.any():
            continue
        ix=select(mask)
        baseh,baseo,basec=outcome(base[mask],units[mask],y[mask],pay[mask])
        basel=day_ledger(ix,date[mask],baseh,baseo,basec)
        outputs={}
        for name,ep in (("incumbent",0),("nll",nll),("top13_roi_floor",boundary)):
            q=p[mask] if ep==0 else predict(x,lp,saved[ep],np.flatnonzero(mask))
            chosen=tickets(q)[0]
            h,o,c=outcome(chosen,units[mask],y[mask],pay[mask])
            d=report(ix,h,o,c,days)
            d["paired"]=evaluate_pair(base[mask],chosen,y[mask],ix)
            d["paired"].pop("transitions")
            d["ci"]=paired_interval(basel,day_ledger(ix,date[mask],h,o,c))
            outputs[name]=d
        results[label]=outputs
    return dict(train=int(train.sum()),validation=int(val.sum()),validation_baseline=ref,history=history,
                checkpoints=dict(nll=nll,top13_roi_floor=boundary),tests=results)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger",type=Path,default=Path("data/results_all_races.csv.gz"))
    ap.add_argument("--manifest",type=Path,default=Path(__file__).with_name("conditional_reference.json"))
    ap.add_argument("--policy",type=Path,default=Path("docs/deadline_policy_results.json"))
    for f in ("schedule","ref","output"):
        ap.add_argument("--"+f,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    manifest=json.loads(a.manifest.read_text())
    frozen=json.loads(a.policy.read_text())["folds"]
    races=all_races(a.ledger,a.schedule)
    fr={}
    for fold,span in SPANS.items():
        r=races.loc[races.date.between(span[0],LATER if fold=="main" else span[-1])].reset_index(drop=True)
        keep,p,n,g=source_matrices(r,a.ref/fold,manifest[fold])
        fr[fold]=model_experiment(r.loc[keep].reset_index(drop=True),p,n,g,span,frozen[fold],fold)
        print(fold,fr[fold]["checkpoints"],flush=True)
    pooled={}
    for name in fr["A"]["tests"]["primary"]:
        x=[f["tests"]["primary"][name] for f in fr.values()]
        q=pack(*(sum(z[k] for z in x) for k in ("n","hits","spent","payout","days")))
        q["gained"]=sum(z["paired"]["gained"] for z in x)
        q["lost"]=sum(z["paired"]["lost"] for z in x)
        pooled[name]=q
    a.output.write_text(json.dumps(dict(pooled=pooled,folds=fr),indent=2)+"\n")
    print(pooled,flush=True)


if __name__=="__main__":
    main()
