"""Offline ablation of neighboring exhibition ST and entry order, using timestamped snapshots."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

import conditional_backtest as bt
from exhibition_trifecta_pilot import correction_features, fit_correction, pick_snapshots, restore_incumbent


def neighbor_features(ex):
    """The next inner/outer boat is located by exhibition course, not lane number."""
    if ex.ndim != 3 or ex.shape[1:] != (6,2) or not np.isfinite(ex).all():
        raise ValueError("Expected complete [race, six lanes, course and ST]")
    c, st = ex.transpose(2,0,1)
    if not np.all(np.sort(c,axis=1)==np.arange(1,7)):
        raise ValueError("Invalid exhibition entry permutation")
    speed = np.abs(st)
    signed_gaps = (speed[:,None,:] - speed[:,:,None])/.10
    order_gap = c[:,None,:] - c[:,:,None]
    inner = (np.clip(signed_gaps,-3,3) * (order_gap==-1)).sum(axis=-1)
    outer = (np.clip(signed_gaps,-3,3) * (order_gap==1)).sum(axis=-1)
    changed = (c != np.arange(1,7)).astype(float)
    # ST delta and entry change can help differently for each finishing position.
    individual = np.stack((inner,outer,changed),axis=-1)[:,bt.PERMS,:].reshape(-1,120,9)
    i,j,k = bt.PERMS.T
    pair = []
    for a,b in ((i,j),(i,k),(j,k)):
        adjacent = np.abs(order_gap[:,a,b])==1
        pair.extend((adjacent.astype(float), adjacent*np.clip(signed_gaps[:,a,b],-3,3)))
    return np.concatenate((individual,np.stack(pair,axis=2)),axis=2)


def evaluate(races, p, ex, minimum):
    y = pd.Categorical(races.tri,categories=bt.COMBOS).codes
    ok = (y>=0) & races.wind.between(0,4).to_numpy() & races.tri_pay.gt(0).to_numpy()
    races,p,ex,y = races.loc[ok].reset_index(drop=True),p[ok],ex[ok],y[ok]
    simple = correction_features(ex)
    expanded = np.concatenate((simple,neighbor_features(ex)),axis=2)
    days = []
    for d in sorted(races.date.unique()):
        train = (races.date < d).to_numpy()
        test = np.flatnonzero(races.date.eq(d).to_numpy())
        if train.sum()<minimum or len(test)<18:
            continue
        base = p[test]
        ref, conf, stakes = bt.tickets(base)
        select = np.argsort(-conf,kind="stable")[:18]
        r = races.iloc[test].reset_index(drop=True)
        z = dict(date=str(pd.Timestamp(d).date()),train=int(train.sum()),candidates=len(test),
                 entry_changed_selected=int((ex[test][select,:,0]!=np.arange(1,7)).any(axis=1).sum()))
        z["incumbent"] = bt.summary(r,y[test],ref,stakes,select,1)
        mask0 = (ref == y[test,None]).any(axis=1)[select]
        for name, x in (("simple", simple), ("neighbors", expanded)):
            coef = fit_correction(p[train],x[train],y[train])
            q = softmax(np.log(np.clip(base,1e-9,1))+x[test]@coef,axis=1)
            top,_,bets = bt.tickets(q)
            z[name] = bt.summary(r,y[test],top,bets,select,1)
            mask = (top == y[test,None]).any(axis=1)[select]
            z[name]["new_hit"] = int((mask & ~mask0).sum())
            z[name]["lost_hit"] = int((~mask & mask0).sum())
        days.append(z)
    if not days:
        raise ValueError("No test days with 18 eligible races")
    return dict(eligible=len(races),days=days,pooled={
        name: bt.pack(*(sum(z[name][k] for z in days) for k in ("n","hits","spent","payout","days")))
        for name in ("incumbent","simple","neighbors")})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshots",type=Path,default=Path("snapshots"))
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--start",default="2026-12-02")
    ap.add_argument("--end",default="2026-12-05")
    ap.add_argument("--lead",type=int,default=5)
    ap.add_argument("--minimum",type=int,default=50)
    args = ap.parse_args()
    if not 1<=args.lead<=30 or args.minimum<1:
        ap.error("Use a lead of 1–30 minutes and at least one training race")
    snap = pick_snapshots(args.snapshots,args.start,args.end,args.lead)
    if not snap:
        raise ValueError("No complete pre-deadline snapshots")
    args.output.mkdir(parents=True,exist_ok=False)
    pd.options.mode.copy_on_write = True
    races,p,ex = restore_incumbent(snap,args.output)
    report = evaluate(races,p,ex,args.minimum)
    report.update(start=args.start,end=args.end,min_lead=args.lead,snapshots=len(snap),reconstructed=len(races))
    (args.output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["pooled"],flush=True)


if __name__=="__main__":
    main()
