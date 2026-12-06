"""Diagnostic: same scores and tickets, same number of selections on each day."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deadline_policy_study import (CAP, COMBOS, LATER, SPANS, all_races, day_ledger, load_reference,
                                   make_progress, outcome, pack, paired_interval, replay, report, slices, tickets)


def day_matched(score, date, selected):
    flag=np.zeros(len(date),dtype=bool)
    flag[selected]=True
    result=[]
    for a,b in slices(date):
        n=int(flag[a:b].sum())
        if n:
            result.extend(a+np.argsort(-score[a:b],kind="stable")[:n])
    return np.array(result,dtype=int)


def swaps(left,right,hit,ret,cost):
    drop=np.setdiff1d(left,right)
    add=np.setdiff1d(right,left)
    if len(drop)!=len(add):
        raise ValueError("Selections do not have matching volume")
    return dict(swaps=len(drop),out_hit=int(hit[drop].sum()),in_hit=int(hit[add].sum()),
                net_hit=int(hit[add].sum()-hit[drop].sum()),
                return_delta=int(ret[add].sum()-ret[drop].sum()),
                stake_delta=int(cost[add].sum()-cost[drop].sum()))


def filling_ceiling(n,hits,days):
    cap=days*CAP
    vacant=cap-n
    if vacant<0:
        raise ValueError("The recorded daily cap was exceeded")
    return dict(vacant=vacant,hit_rate_if_all_extra_hit=(hits+vacant)/cap,
                extra_hits_still_needed=max(0,int(np.ceil(.87*cap))-hits-vacant))


def evaluate(r,p,policy,span,fold):
    _,t,end=map(pd.Timestamp,span)
    train=r.date.lt(pd.Timestamp(policy["selection_start"])).to_numpy()
    top,prob,stake=tickets(p)
    conf=prob.sum(1)
    y=pd.Categorical(r.tri,categories=COMBOS).codes
    hit,ret,cost=outcome(top,stake,y,r.tri_pay.to_numpy())
    dates=r.date.to_numpy()
    progress=make_progress(r.loc[train],r)
    args={k:policy["policies"]["deadline_paced"][k] for k in ("threshold","pace","late")}
    test=r.date.between(t,end).to_numpy()
    late=r.date.gt(end).to_numpy() if fold=="main" else np.zeros(len(r),bool)
    out={}
    ledger={}
    for name,mask,days in (("primary",test,(end-t).days+1),
                            ("later",late,(pd.Timestamp(LATER)-end).days)):
        if not mask.any():
            continue
        q,dt=conf[mask],dates[mask]
        h,o,s=hit[mask],ret[mask],cost[mask]
        l=replay(q,dt,progress[mask],**args)
        m=day_matched(q,dt,l)
        online=report(l,h,o,s,days)
        matched=report(m,h,o,s,days)
        ld=day_ledger(l,dt,h,o,s)
        md=day_ledger(m,dt,h,o,s)
        if not np.array_equal(ld.n,md.n):
            raise ValueError("Selections are not matched per day")
        out[name]=dict(deadline=online,matched_lookahead=matched,exchanges=swaps(l,m,h,o,s),
                       paired=paired_interval(ld,md),filling_ceiling=filling_ceiling(online["n"],online["hits"],days))
        ledger[name]=(ld,md)
    return out,ledger


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger",type=Path,default=Path("data/results_all_races.csv.gz"))
    ap.add_argument("--manifest",type=Path,default=Path(__file__).with_name("conditional_reference.json"))
    ap.add_argument("--policy",type=Path,default=Path("docs/deadline_policy_results.json"))
    for k in ("schedule","ref","output"):
        ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    man=json.loads(a.manifest.read_text())
    cfg=json.loads(a.policy.read_text())["folds"]
    races=all_races(a.ledger,a.schedule)
    results={}
    ledger=[]
    for f,span in SPANS.items():
        r=races.loc[races.date.between(span[0],LATER if f=="main" else span[-1])].reset_index(drop=True)
        p,keep=load_reference(r,a.ref/f,man[f])
        results[f],logs=evaluate(r.loc[keep].reset_index(drop=True),p[keep],cfg[f],span,f)
        ledger.append(logs["primary"])
    p={}
    for key in ("deadline","matched_lookahead"):
        items=[r["primary"][key] for r in results.values()]
        p[key]=pack(*(sum(v[k] for v in items) for k in ("n","hits","spent","payout","days")))
    p["exchanges"]={k:sum(x["primary"]["exchanges"][k] for x in results.values())
                     for k in next(iter(results.values()))["primary"]["exchanges"]}
    p["paired"]=paired_interval(*[pd.concat(x) for x in zip(*ledger)])
    p["filling_ceiling"]=filling_ceiling(*(p["deadline"][k] for k in ("n","hits","days")))
    a.output.write_text(json.dumps(dict(pooled=p,folds=results),indent=2)+"\n")
    print(p,flush=True)


if __name__=="__main__":
    main()
