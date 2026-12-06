"""Offline capacity policy using published schedules and only earlier score distributions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deadline_policy_study import (CAP, COMBOS, HIT_GOAL, KEY, LATER, RETURN_GOAL, SPANS, all_races,
                                   day_ledger, load_reference, make_progress, minutes, outcome,
                                   pack, paired_interval, replay, report, slices, tickets)
from matched_deadline_headroom import day_matched


def empirical(values):
    q=np.sort(np.asarray(values,float))
    return q,np.r_[np.cumsum(q[::-1])[::-1],0.]


def center_grid(draw,threshold):
    """Calculate E[max(score-threshold,0)], including non-opportunities scored as zero."""
    q,sums=draw
    idx=np.searchsorted(q,threshold,side="right")
    return (sums[idx]-(len(q)-idx)*threshold)/len(q)


def fit_draws(schedule, earlier):
    a=schedule.loc[earlier].copy()
    a["sample"]=a.score.fillna(0)
    d={"global":empirical(a["sample"])}
    for cols,prefix in ((["jcd","hour"],"venue_hour"),(["hour"],"hour"),(["jcd"],"venue")):
        for k,r in a.groupby(cols[0] if len(cols)==1 else cols):
            if len(r)>=80:
                d[(prefix,k)]=empirical(r["sample"])
    return d


def slot_draw(draws,venue,hour):
    return draws.get(("venue_hour",(venue,hour)),
                     draws.get(("hour",hour),draws.get(("venue",venue),draws["global"])))


def schedule_thresholds(drawlist, floor, cap=CAP):
    """Future opportunity value for each available slot count, independent of today's scores."""
    ahead = np.zeros(cap+1)
    th = np.empty((len(drawlist),cap+1))
    th[:,0]=np.inf
    for i in range(len(drawlist)-1,-1,-1):
        delta = np.maximum(ahead[1:]-ahead[:-1],0.)
        th[i,1:]=floor+delta
        ahead[1:]+=center_grid(drawlist[i],th[i,1:])
    return th


def apply_thresholds(observed,th,cap=CAP):
    left=cap
    take=[]
    for i,q in enumerate(observed):
        if np.isfinite(q) and left and q>=th[i,left]:
            take.append(i)
            left-=1
    return np.asarray(take,int)


def run(schedule, model, floor):
    rows=[]; d=schedule.date.to_numpy()
    scores=schedule.score.to_numpy()
    ix=schedule.row.to_numpy()
    kernels=[slot_draw(model,j,h) for j,h in zip(schedule.jcd,schedule.hour)]
    for a,b in slices(d):
        limit=schedule_thresholds(kernels[a:b],floor)
        selected=apply_thresholds(scores[a:b],limit)+a
        rows.extend(ix[selected].astype(int))
    return np.asarray(rows,dtype=int)


def read_slots(schedule):
    s=pd.read_csv(schedule,usecols=KEY+["deadline"],parse_dates=["date"])
    s["minute"]=minutes(s.deadline)
    s=s.dropna(subset=["minute"])
    if s.duplicated(KEY).any():
        raise ValueError("Duplicate schedule rows")
    s["hour"]=(s.minute//60).astype(int)
    return s


def evaluate(r,p,slots,policy,span,fold):
    v,t,end=map(pd.Timestamp,span)
    cutoff=pd.Timestamp(policy["selection_start"])
    top,qs,units=tickets(p)
    y=pd.Categorical(r.tri,categories=COMBOS).codes
    hit,ret,cost=outcome(top,units,y,r.tri_pay.to_numpy())
    conf=qs.sum(1)
    dates=r.date.to_numpy()
    progress=make_progress(r.loc[r.date.lt(cutoff)],r)
    options={k:policy["policies"]["deadline_paced"][k] for k in ("threshold","pace","late")}
    a=r[KEY].assign(score=conf,row=np.arange(len(r)))
    last=pd.Timestamp(LATER) if fold=="main" else end
    s=slots.loc[slots.date.between(v,last)].merge(a,on=KEY,how="left",validate="one_to_one"
                 ).sort_values(["date","minute","jcd","rno"]).reset_index(drop=True)
    fitted=fit_draws(s,s.date.lt(cutoff))
    valid=s.loc[s.date.between(cutoff,t,inclusive="left")]
    nd=(t-cutoff).days
    grid=[]
    for f in (.45,.53,.60,.64,.68,.71,.73,.75,.77,.79):
        ix=run(valid,fitted,f)
        stats=report(ix,hit,ret,cost,nd)
        if not stats["n"]:
            continue
        gap=max((HIT_GOAL-stats["hit_rate"])/HIT_GOAL,(RETURN_GOAL-stats["roi"])/RETURN_GOAL)
        grid.append((max(17.5-stats["per_day"],0),gap,f,stats))
    chosen=min(grid,key=lambda a:a[:3])
    floor=chosen[2]
    out={}
    tables={}
    for label,start,stop in (("primary",t,end),("later",end+pd.Timedelta(days=1),last)):
        if start>stop:
            continue
        mask=r.date.between(start,stop).to_numpy()
        idx=np.flatnonzero(mask)
        n=(stop-start).days+1
        before=idx[replay(conf[mask],dates[mask],progress[mask],**options)]
        plan=run(s.loc[s.date.between(start,stop)],fitted,floor)
        diag=idx[day_matched(conf[mask],dates[mask],np.searchsorted(idx,plan))]
        rows={"deadline":before,"schedule_value":plan,"lookahead_matched_to_schedule":diag}
        d={k:report(ix,hit,ret,cost,n) for k,ix in rows.items()}
        dfs={key:day_ledger(ix,dates,hit,ret,cost) for key,ix in rows.items()}
        d["difference"]=paired_interval(dfs["deadline"],dfs["schedule_value"])
        out[label]=d
        tables[label]=dfs
    return dict(floor=floor,validation=grid,tests=out),tables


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
    manifest=json.loads(a.manifest.read_text())
    fixed=json.loads(a.policy.read_text())["folds"]
    schedule=read_slots(a.schedule)
    races=all_races(a.ledger,a.schedule)
    folds={}
    dfs=[]
    for f,span in SPANS.items():
        r=races.loc[races.date.between(span[0],LATER if f=="main" else span[-1])].reset_index(drop=True)
        p,ok=load_reference(r,a.ref/f,manifest[f])
        folds[f],tables=evaluate(r.loc[ok].reset_index(drop=True),p[ok],schedule,fixed[f],span,f)
        dfs.append(tables["primary"])
        print(f,folds[f]["floor"],{n:(s["per_day"],s["hit_rate"],s["roi"]) for n,s
                                      in folds[f]["tests"]["primary"].items() if n!="difference"},flush=True)
    pooled={}
    for name in dfs[0]:
        rows=[f["tests"]["primary"][name] for f in folds.values()]
        pooled[name]=pack(*(sum(r[k] for r in rows) for k in ("n","hits","spent","payout","days")))
    pooled["difference"]=paired_interval(*[pd.concat([a[name] for a in dfs])
                                          for name in ("deadline","schedule_value")])
    a.output.write_text(json.dumps(dict(folds=folds,pooled=pooled),indent=2)+"\n")
    print(pooled,flush=True)


if __name__=="__main__":
    main()
