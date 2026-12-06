"""Offline test of allocation only: fixed races, 13 tickets, and cost per race."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from deadline_policy_study import (COMBOS, SPANS, LATER, all_races, day_ledger, hindsight, make_progress,
                                   outcome, pack, paired_interval, realloc, replay, report, tickets)
from prefix_recovery_study import LANES, source_matrices

MODES=("incumbent","power","direct_return","conditional_pay","validation_choice")


def design(ix,p,n,g,r):
    path = LANES[ix]
    pin = np.maximum(np.take_along_axis(p,ix,axis=1),1e-10)
    rn = np.log(np.maximum(np.take_along_axis(n,ix,axis=1),1e-10))
    rg = np.log(np.maximum(np.take_along_axis(g,ix,axis=1),1e-10))
    pair = p.reshape(-1,30,4).sum(2)
    win = pair.reshape(-1,6,5).sum(2)
    mp = np.maximum(np.take_along_axis(pair,ix//4,axis=1),1e-10)
    mw = np.maximum(np.take_along_axis(win,ix//20,axis=1),1e-10)
    peak = p.max(1,keepdims=True)
    shape=pin.shape
    fields = [np.log(pin),np.log(pin/peak),rn-rg,np.log(mw),np.log(mp/mw),np.log(pin/mp),
              np.broadcast_to(win[:,0,None],shape),
              np.broadcast_to(r.rno.to_numpy()[:,None],shape),
              np.broadcast_to(r.jcd.to_numpy()[:,None],shape),
              np.broadcast_to(r.minute.to_numpy()[:,None],shape)]
    return np.concatenate((np.stack(fields,axis=2),path),axis=2).astype(np.float32)


def assign(weight, units):
    """Keep the exact per-race budget of the incumbent, including rounding."""
    remain=units.sum(1)-units.shape[1]
    expected=remain[:,None]*weight/weight.sum(1,keepdims=True)
    floor=np.floor(expected).astype(int)
    priority=np.argsort(floor-expected,axis=1,kind="stable").argsort(axis=1,kind="stable")
    return 1+floor+(priority<(remain-floor.sum(1))[:,None])


def tilted(base_probs, return_score, units, power):
    # Bounded reallocations: no stake may be increased or cut by an unbounded score.
    center=np.median(return_score,axis=1,keepdims=True)
    move=np.exp(np.clip(power*(return_score-center),-.4,.4))
    return assign(base_probs**2*move,units)


def fitted_scores(top,p,n,g,r,y,pay,train):
    cfg=dict(max_iter=115,max_leaf_nodes=10,min_samples_leaf=200,
             learning_rate=.055,l2_regularization=8.)
    x=design(top,p,n,g,r)
    nrows,nclass,nfeatures=x.shape
    direct_target=(top[train]==y[train,None])*np.minimum(pay[train,None]/100.,60.)
    direct=HistGradientBoostingRegressor(**cfg).fit(x[train].reshape(-1,nfeatures),direct_target.ravel())
    direct_scores=direct.predict(x.reshape(-1,nfeatures)).reshape(nrows,nclass)
    r_train=r.loc[train].reset_index(drop=True)
    wins=design(y[train,None],p[train],n[train],g[train],r_train)[:,0,:]
    cond=HistGradientBoostingRegressor(**cfg).fit(wins,np.log(np.clip(pay[train]/100.,1.,80.)))
    conditional_scores=cond.predict(x.reshape(-1,nfeatures)).reshape(nrows,nclass)
    conditional_scores=np.exp(conditional_scores)*np.take_along_axis(p,top,axis=1)
    return direct_scores,conditional_scores


def analyze(r,p,n,g,span,frozen,fold):
    first,start,end=map(pd.Timestamp,span)
    cut=pd.Timestamp(frozen["selection_start"])
    train=r.date.lt(cut).to_numpy()
    cal=r.date.between(cut,start,inclusive="left").to_numpy()
    main=r.date.between(start,end).to_numpy()
    late=r.date.gt(end).to_numpy() if fold=="main" else np.zeros(len(r),dtype=bool)
    y=pd.Categorical(r.tri,categories=COMBOS).codes
    pay=r.tri_pay.to_numpy()
    top,ps,unit=tickets(p)
    q=ps.sum(1)
    dates=r.date.to_numpy()
    progress=make_progress(r.loc[train],r)
    args={k:frozen["policies"]["deadline_paced"][k] for k in ("threshold","pace","late")}
    direct,conditional=fitted_scores(top,p,n,g,r,y,pay,train)
    def selected(mask,mode):
        return replay(q[mask],dates[mask],progress[mask],**args) if mode=="deadline" else hindsight(q[mask],dates[mask])
    cv_idx=selected(cal,"deadline")
    days=(start-cut).days
    totals={"incumbent":unit}
    cvgrid={}
    params={}
    def calibration(a):
        h,p,s=outcome(top[cal],a,y[cal],pay[cal])
        return report(cv_idx,h,p,s,days)
    cvgrid["incumbent"]=[[None,calibration(unit[cal])]]
    for name,sc,values in (("power",None,(.5,1,1.5,2,2.5,3.)),
                           ("direct_return",direct,(.5,1.5,3.)),
                           ("conditional_pay",conditional,(.5,1.5,3.))):
        def units(mask,w):
            if name=="power":
                return realloc(ps[mask],unit[mask],w)
            return tilted(ps[mask],sc[mask],unit[mask],w)
        cvgrid[name]=[[a,calibration(units(cal,a))] for a in values]
        best=max(cvgrid[name],key=lambda x:(x[1]["roi"],-x[0]))
        params[name]=best[0:2]
        totals[name]=units(np.ones(len(r),dtype=bool),best[0])
    method=max(params,key=lambda k:params[k][1]["roi"])
    if params[method][1]["roi"]<=cvgrid["incumbent"][0][1]["roi"]:
        method="incumbent"
    totals["validation_choice"]=totals[method]
    blocks={}
    for period,mask,ndays in (("primary",main,(end-start).days+1),
                             ("later",late,(pd.Timestamp(LATER)-end).days)):
        if not mask.any():
            continue
        piece={}
        for mode in ("deadline","full_day"):
            ix=selected(mask,mode)
            x={}; reference=None
            for name,stake in totals.items():
                h,o,s=outcome(top[mask],stake[mask],y[mask],pay[mask])
                item=report(ix,h,o,s,ndays)
                daily=day_ledger(ix,dates[mask],h,o,s)
                if reference is None:
                    reference=daily
                item["difference_ci"]=paired_interval(reference,daily)
                x[name]=item
            piece[mode]=x
        blocks[period]=piece
    return dict(fit_races=int(train.sum()),calibration=cvgrid,parameters=params,selected=method,tests=blocks)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ledger",type=Path,default=Path("data/results_all_races.csv.gz"))
    p.add_argument("--policy",type=Path,default=Path("docs/deadline_policy_results.json"))
    p.add_argument("--manifest",type=Path,default=Path(__file__).with_name("conditional_reference.json"))
    for key in ("schedule","ref","output"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    manifest=json.loads(a.manifest.read_text())
    frozen=json.loads(a.policy.read_text())["folds"]
    r=all_races(a.ledger,a.schedule)
    folds={}
    for f,win in SPANS.items():
        raw=r.loc[r.date.between(win[0],LATER if f=="main" else win[-1])].reset_index(drop=True)
        ok,b,n,g=source_matrices(raw,a.ref/f,manifest[f])
        folds[f]=analyze(raw.loc[ok].reset_index(drop=True),b,n,g,win,frozen[f],f)
        print(f,"chosen",folds[f]["selected"],flush=True)
    allresult={}
    for m in ("deadline","full_day"):
        allresult[m]={}
        for name in MODES:
            rows=[v["tests"]["primary"][m][name] for v in folds.values()]
            allresult[m][name]=pack(*(sum(x[k] for x in rows) for k in ("n","hits","spent","payout","days")))
    a.output.write_text(json.dumps(dict(folds=folds,pooled=allresult),indent=2)+"\n")
    print(allresult["deadline"],flush=True)


if __name__=="__main__":
    main()
