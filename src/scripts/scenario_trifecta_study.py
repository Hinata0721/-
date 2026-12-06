"""Offline, chronological ablation of racer/course tactics and a multi-task scenario model."""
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
from residual_trifecta_study import BOAT_COLUMNS, apply_delta, calibration

NOV_FROM, NOV_END = "2026-10-19", "2026-11-30"
STYLE = ("nige","sashi","makuri","attack_top3","st_sd","starts")
TECHNIQUES = {"逃げ":0,"差し":1,"まくり":2,"まくり差し":2,"抜き":3,"恵まれ":3}
COUNTS = ("n","nige","sashi","makuri","attack_n","attack_top","st_n","st","st2")


def style_ledger(boats, past_races):
    """Cumulative race-day counters. Retrieval must strictly precede prediction date."""
    key=bt.KEY
    b=boats[key+["toban","course","finish","st_race"]].merge(
        past_races[key+["kimarite"]],on=key,validate="many_to_one")
    b=b.loc[b.course.between(1,6) & b.toban.notna()].copy()
    b["course"]=b.course.astype(int)
    finish=pd.to_numeric(b.finish,errors="coerce")
    tactic=b.kimarite.map(TECHNIQUES)
    start=pd.to_numeric(b.st_race,errors="coerce").where(lambda x:x.between(0,.8))
    b=b[["date","toban","course"]].assign(n=1,nige=(finish.eq(1)&tactic.eq(0)),
             sashi=(finish.eq(1)&tactic.eq(1)),makuri=(finish.eq(1)&tactic.eq(2)),
             attack_n=(tactic.eq(2)&~finish.eq(1)),attack_top=(tactic.eq(2)&finish.between(2,3)),
             st_n=start.notna(),st=start.fillna(0),st2=start.fillna(0)**2)
    groups=["toban","course"]
    daily=b.groupby(groups+["date"],sort=True)[list(COUNTS)].sum().reset_index()
    daily[list(COUNTS)]=daily.groupby(groups,sort=False)[list(COUNTS)].cumsum()
    return daily.sort_values("date")


def style_lookup(ledger, dates, racers):
    """Candidate start position is the assigned lane, not the realized course."""
    q=pd.DataFrame(dict(date=np.repeat(np.asarray(dates),6),
                        toban=racers.ravel(),course=np.tile(np.arange(1,7),len(dates))))
    q["order"]=np.arange(len(q))
    d=pd.merge_asof(q.sort_values("date"),ledger,on="date",by=["toban","course"],
                    direction="backward",allow_exact_matches=False).sort_values("order")
    c=d[list(COUNTS)].fillna(0)
    prior_n, prior_mean, prior_sd = 8, .16, .045
    moment2 = (c.st2 + prior_n*(prior_mean**2+prior_sd**2))/(c.st_n+prior_n)
    mean = (c.st + prior_n*prior_mean)/(c.st_n+prior_n)
    start_sd=np.sqrt((moment2-mean**2).clip(lower=0))
    styles=np.column_stack(((c.nige+.8)/(c.n+20),(c.sashi+.45)/(c.n+20),
                            (c.makuri+.75)/(c.n+20),(c.attack_top+4)/(c.attack_n+10),
                            start_sd,np.log1p(c.n)))
    return styles.astype(np.float32).reshape(-1,6,len(STYLE))


class ScenarioModel(nn.Module):
    def __init__(self,n_features):
        super().__init__()
        self.boat=nn.Sequential(nn.Linear(n_features,24),nn.LayerNorm(24),nn.SiLU())
        self.scenario=nn.Sequential(nn.Linear(24*6+6,32),nn.SiLU(),nn.Linear(32,4))
        self.scorer=nn.Sequential(nn.Linear(24*3+4+1,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)
        self.register_buffer("perm",torch.from_numpy(bt.PERMS.copy()))

    def forward(self,x,lp):
        h=self.boat(x)
        first=lp.exp().reshape(-1,6,20).sum(dim=2)
        s=self.scenario(torch.cat((h.flatten(1),first),dim=1))
        c=s.softmax(dim=1)[:,None,:].expand(-1,120,-1)
        boats=h[:,self.perm,:].reshape(len(x),120,-1)
        d=self.scorer(torch.cat((boats,c,lp[...,None]/5.),dim=2)).squeeze(-1)
        return d-d.mean(dim=1,keepdim=True),s


def fit(x, base, y, ktype, train, stop, seed=20261206, epochs=8):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=ScenarioModel(x.shape[-1])
    opt=torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.015)
    tx=torch.from_numpy(x)
    lp=torch.from_numpy(np.log(np.clip(base,1e-8,1)))
    yy,kk=(torch.from_numpy(a.astype(np.int64)) for a in (y,ktype))
    tr,va=np.flatnonzero(train),np.flatnonzero(stop)
    if len(tr)==0 or len(va)==0:
        raise ValueError("Training and stopping blocks must be nonempty")
    best,epbest,state=np.inf,0,None
    batch=384
    for ep in range(1,epochs+1):
        model.train()
        for ix in np.array_split(rng.permutation(tr),(len(tr)+batch-1)//batch):
            d,logit=model(tx[ix],lp[ix])
            z=lp[ix]+d
            targ=yy[ix,None]
            gap=z.scatter(1,targ,-torch.inf).topk(13,dim=1).values[:,-1:] - z.gather(1,targ)
            mask=kk[ix]>=0
            aux=F.cross_entropy(logit[mask],kk[ix][mask]) if mask.any() else z.new_zeros(())
            loss=F.cross_entropy(z,yy[ix]) + .25*aux + .10*F.softplus(gap/.5).mean() + .02*d.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        model.eval()
        with torch.inference_mode():
            loss=sum(float(F.cross_entropy(lp[i]+model(tx[i],lp[i])[0],yy[i],reduction="sum"))
                     for i in np.array_split(va,(len(va)+batch-1)//batch))/len(va)
        print(f"scenario epoch {ep}, stop NLL {loss:.6f}",flush=True)
        if loss<best-1e-4:
            best,epbest,state=loss,ep,deepcopy(model.state_dict())
        elif ep-epbest>=3:
            break
    if state is None:
        raise ValueError("No valid stopping epoch")
    model.load_state_dict(state)
    with torch.inference_mode():
        outs=[model(a,b) for a,b in zip(tx.split(batch),lp.split(batch))]
    return (np.concatenate([o[0].numpy() for o in outs]),
            np.concatenate([o[1].argmax(dim=1).numpy() for o in outs]),
            dict(epoch=epbest,stop_nll=best))


def at_volume(races, labels, p, days, limit, fixed=None):
    top, conf, stake=bt.tickets(p)
    if fixed is None:
        order=np.argsort(-conf,kind="stable")
        rank=pd.Series(races.date.to_numpy()[order]).groupby(races.date.to_numpy()[order],sort=False).cumcount()
        fixed=order[rank.to_numpy()<limit]
    return bt.summary(races,labels,top,stake,fixed,days)


def evaluate_november(races,labels,base,models):
    days=(pd.Timestamp(NOV_END)-pd.Timestamp(NOV_FROM)).days+1
    ix=daily18(races.date,base)
    return {n:{MODE:at_volume(races,labels,p,days,18),
               SAME_RACES:at_volume(races,labels,p,days,18,ix)} for n,p in models.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features",type=Path,required=True)
    ap.add_argument("--reference-dir",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--boats",type=Path,default=Path("work/k_boats.parquet"))
    ap.add_argument("--races",type=Path,default=Path("work/k_races.parquet"))
    ap.add_argument("--manifest",type=Path,default=Path(__file__).with_name("conditional_reference.json"))
    ap.add_argument("--threads",type=int,default=3)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True,exist_ok=False)
    out=args.output/"summary.json"
    refs=json.loads(args.manifest.read_text())
    km=pd.read_parquet(args.races,columns=bt.KEY+["kimarite"])
    km["date"]=pd.to_datetime(km.date)
    kb=pd.read_parquet(args.boats,columns=bt.KEY+["toban","course","finish","st_race"])
    kb["date"]=pd.to_datetime(kb.date)
    ledger=style_ledger(kb[kb.date<=NOV_END],km[km.date<=NOV_END])
    del kb
    races,raw,racers,_,labels,fields=bt.load_features(args.features,end=NOV_END)
    tactics= races[bt.KEY].merge(km,on=bt.KEY,how="left",validate="one_to_one").kimarite.map(TECHNIQUES).fillna(-1).to_numpy()
    ii=[fields.index(c) for c in BOAT_COLUMNS]
    report=dict(folds={},style=list(STYLE),boat_features=list(BOAT_COLUMNS))
    names=("incumbent","scenario_only","scenario_and_history")
    for fold,span in bt.FOLDS.items():
        v,t,end=map(pd.Timestamp,span)
        extended=pd.Timestamp(NOV_END) if fold=="main" else end
        ok=races.date.between(v,extended).to_numpy() & races.wind.between(0,4).to_numpy() & (labels>=0) & races.tri_pay.gt(0).to_numpy()
        idx=np.flatnonzero(ok)
        ref,mask=bt.load_reference(races.iloc[idx],args.reference_dir/fold,refs[fold])
        ix=idx[mask]
        r=races.iloc[ix].reset_index(drop=True)
        y=labels[ix]
        base=ref[mask]
        scenario_labels=tactics[ix]
        previous=np.flatnonzero((races.date<v).to_numpy() & (labels>=0))
        x,_,_=bt.preprocess(raw,previous,fields)
        core=x[ix][:,:,ii]
        del x
        style=style_lookup(ledger,r.date,racers[ix])
        days=(t-v).days
        stop=v+pd.Timedelta(days=int(.6*days))
        cal=v+pd.Timedelta(days=int(.8*days))
        tr=r.date.lt(stop).to_numpy()
        val=r.date.between(stop,cal,inclusive="left").to_numpy()
        tune=r.date.between(cal,t,inclusive="left").to_numpy()
        standard=r.date.le(end).to_numpy()
        hold=r.date.between(t,end).to_numpy()
        preds={"incumbent":base}
        entry=dict(details={},common=int(mask.sum()),eligible=len(mask))
        for use,name in ((False,"scenario_only"),(True,"scenario_and_history")):
            a=style.copy() if use else np.zeros_like(style)
            if use:
                mean=a[tr].mean(axis=(0,1)); sd=a[tr].std(axis=(0,1))
                a=np.clip((a-mean)/np.maximum(sd,1e-6),-6,6)
            delta, predicted, fit_info=fit(np.concatenate((core,a),axis=2),base,y,scenario_labels,tr,val)
            scale,grid=calibration(r.loc[tune].reset_index(drop=True),y[tune],base[tune],delta[tune],(t-cal).days)
            preds[name]=apply_delta(base,delta,scale)
            target=hold & (scenario_labels>=0)
            entry["details"][name]=dict(**fit_info,scale=scale,grid=grid,test_count=int(target.sum()),
                tactic_accuracy=float(np.mean(predicted[target]==scenario_labels[target])))
            print(f"{fold} {name}: scale {scale}",flush=True)
        entry["models"]={n:bt.evaluate(r.loc[standard].reset_index(drop=True),y[standard],p[standard],fold)
                         for n,p in preds.items()}
        day_count=(end-t).days+1
        entry["volume_frontier"]={str(cap):at_volume(r.loc[hold].reset_index(drop=True),y[hold],base[hold],day_count,cap)
                                  for cap in (4,6,9,12,18)}
        report["folds"][fold]=entry
        if fold=="main":
            nov=r.date.ge(NOV_FROM).to_numpy()
            if not nov.any():
                raise ValueError("No later holdout data")
            report["later_holdout"]=evaluate_november(r.loc[nov].reset_index(drop=True),y[nov],base[nov],{n:p[nov] for n,p in preds.items()})
        out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    report["pooled"]={}
    for n in names:
        report["pooled"][n]={}
        for mode in (MODE,"validation_cutoff"):
            rows=[v["models"][n][mode] for v in report["folds"].values()]
            report["pooled"][n][mode]=bt.pack(*(sum(m[k] for m in rows) for k in ("n","hits","spent","payout","days")))
    report["volume_frontier"]={}
    for cap in (4,6,9,12,18):
        rows=[v["volume_frontier"][str(cap)] for v in report["folds"].values()]
        report["volume_frontier"][str(cap)]=bt.pack(*(sum(m[k] for m in rows) for k in ("n","hits","spent","payout","days")))
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
