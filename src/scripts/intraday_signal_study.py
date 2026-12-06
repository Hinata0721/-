"""Offline same-day venue and racer residuals, using conservative result-availability proxies."""
import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from deadline_policy_study import (COMBOS, KEY, LATER, SPANS, all_races, hindsight, load_reference,
                                   make_progress, minutes, outcome, pack, replay, report, tickets)
from prefix_recovery_study import CANDIDATE, LANES, evaluate_pair, fuse, locations, split

MODES = ("incumbent","venue_residual","racer_residual","combined","validation_choice")
JST = timezone(timedelta(hours=9))


def rider_table(path):
    rows=pd.read_csv(path,usecols=KEY+["lane","toban"],parse_dates=["date"])
    if rows.duplicated(KEY+["lane"]).any():
        raise ValueError("Duplicated program lane")
    wide=rows.pivot(index=KEY,columns="lane",values="toban").reindex(columns=range(1,7))
    return wide.dropna().astype(int)


def state_as_of(race, p, y, riders, lag):
    """Outcome p/t is registered only at a strictly earlier race deadline plus lag minutes."""
    if lag<=0:
        raise ValueError("Non-positive settlement lag is not comparable")
    n=len(race)
    if y.shape!=(n,) or riders.shape!=(n,6) or not np.isfinite(race.minute).all():
        raise ValueError("Invalid race alignment")
    first,second,_=split(p)
    predicted_top3=np.column_stack([p[:,(LANES==j).any(1)].sum(1) for j in range(6)])
    known = y>=0
    order = LANES[np.maximum(y,0)]
    at = race.minute.to_numpy()
    x=np.zeros((n,6,4),dtype=np.float32)
    coverage=np.zeros(n,int)
    for ix in race.groupby(["date","jcd"],sort=False).indices.values():
        ix=ix[np.argsort(at[ix],kind="stable")]
        cursor=0
        start_delta=np.zeros(6)
        second_delta=np.zeros(6)
        count=0
        form_delta=defaultdict(float)
        form_count=defaultdict(int)
        for j in ix:
            while cursor<len(ix) and at[ix[cursor]]+lag<=at[j]:
                i=ix[cursor];cursor+=1
                if not known[i]:
                    continue
                a,b,_=order[i]
                start_delta-=first[i,0]
                start_delta[a]+=1
                cand=CANDIDATE[1][a]
                second_delta[cand]-=second[i,a]
                second_delta[b]+=1
                count+=1
                podium=np.isin(np.arange(6),order[i])
                diff=podium-predicted_top3[i]
                for rider,d in zip(riders[i],diff):
                    if rider>0:
                        form_count[rider]+=1
                        form_delta[rider]+=d
            coverage[j]=count
            x[j,:,0]=start_delta/(count+4)
            x[j,:,1]=second_delta/(count+4)
            x[j,:,2]=[form_delta.get(i,0.)/(form_count.get(i,0)+2) for i in riders[j]]
            x[j,:,3]=[form_count.get(i,0)>0 for i in riders[j]]
    return x,coverage


def effect(p,y,states,train,columns):
    legs=split(p)
    prediction=[]
    info=[]
    ix=np.flatnonzero(train)
    for k,(parents,z) in enumerate(locations(y)[:2]):
        x=states[:,CANDIDATE[k],:][:,:,:,columns]
        logits=np.log(np.clip(legs[k],1e-12,1))
        xx=x[ix,parents[ix]]
        ll=logits[ix,parents[ix]]
        yy=z[ix]
        obs=np.arange(len(ix))
        def obj(b):
            v=ll+xx@b
            h=softmax(v,axis=1)
            score=np.mean(logsumexp(v,axis=1)-v[obs,yy])+.003*(b@b)
            h[obs,yy]-=1
            return score,np.einsum("ij,ijk->k",h,xx)/len(ix)+.006*b
        res=minimize(obj,np.zeros(len(columns)),jac=True,method="L-BFGS-B")
        if not res.success or not np.isfinite(res.x).all():
            raise ValueError(res.message)
        info.append(res.x.tolist())
        prediction.append(softmax(logits+x@res.x,axis=2))
    return fuse((prediction[0],prediction[1],legs[2])),info


def study(r,p,y,riders,fold,span,policy,lag):
    v,t,end=map(pd.Timestamp,span)
    cut=pd.Timestamp(policy["selection_start"])
    train=r.date.lt(cut).to_numpy()
    val=r.date.between(cut,t,inclusive="left").to_numpy()
    test=r.date.between(t,end).to_numpy()
    later=r.date.gt(end).to_numpy() if fold=="main" else np.zeros(len(r),dtype=bool)
    states,coverage=state_as_of(r,p,y,riders,lag)
    baseline,probs,unit=tickets(p)
    mass=probs.sum(1)
    time=r.date.to_numpy()
    progress=make_progress(r.loc[train],r)
    pay=r.tri_pay.to_numpy()
    pace={k:policy["policies"]["deadline_paced"][k] for k in ("threshold","pace","late")}
    def sel(mask,mode):
        return replay(mass[mask],time[mask],progress[mask],**pace) if mode=="deadline" else hindsight(mass[mask],time[mask])
    models={"incumbent":p}
    coeff={}
    for k,cols in (("venue_residual",[0,1]),("racer_residual",[2,3]),("combined",[0,1,2,3])):
        models[k],coeff[k]=effect(p,y,states,train,cols)
    picks={"incumbent":baseline}
    cv_idx=sel(val,"deadline")
    cvdays=(t-cut).days
    cv={}
    for name,model in models.items():
        pick=tickets(model)[0] if name!="incumbent" else baseline
        picks[name]=pick
        h,o,c=outcome(pick[val],unit[val],y[val],pay[val])
        cv[name]=report(cv_idx,h,o,c,cvdays)
    chosen=max((name for name,obj in cv.items() if obj["roi"]>=cv["incumbent"]["roi"]),
               key=lambda n:(cv[n]["hit_rate"],cv[n]["roi"],n=="incumbent"))
    picks["validation_choice"]=picks[chosen]
    blocks={}
    cover={}
    for what,mask,days in (("primary",test,(end-t).days+1),
                           ("later",later,(pd.Timestamp(LATER)-end).days)):
        if not mask.any():
            continue
        block={}
        notes={}
        for mode in ("deadline","full_day"):
            ix=sel(mask,mode)
            race_coverage=coverage[mask][ix]
            form_coverage=states[mask][ix,:,3].any(1)
            notes[mode]=dict(n=len(ix),with_earlier_result=int((race_coverage>0).sum()),
                             with_prior_same_racer=int(form_coverage.sum()),
                             complete_program=int(((riders[mask][ix]>0).sum(1)==6).sum()))
            items={}
            for name, pick in picks.items():
                h,o,c=outcome(pick[mask],unit[mask],y[mask],pay[mask])
                d=report(ix,h,o,c,days)
                d["paired"]=evaluate_pair(baseline[mask],pick[mask],y[mask],ix)
                use=ix[form_coverage]
                d["has_racer_history"]=report(use,h,o,c,days)
                items[name]=d
            block[mode]=items
        blocks[what]=block
        cover[what]=notes
    return dict(calibration=cv,coeff=coeff,chosen=chosen,coverage=cover,tests=blocks)


def time_audit(logdir, deadlines, cutoffs=(30,45,75)):
    """Only logged 'at' timestamps can verify arrival; absent times are not imputed."""
    report={str(k):dict(comparisons=0,logged_available=0) for k in cutoffs}
    files=[]
    for f in sorted(logdir.glob("*.json")):
        if f.stem not in set(deadlines.date.dt.strftime("%Y-%m-%d")):
            continue
        try:
            ledger=json.loads(f.read_text())
        except (ValueError,OSError):
            continue
        this=deadlines.loc[deadlines.date.eq(pd.Timestamp(f.stem))]
        schedule={(row.jcd,row.rno):row.minute for row in this.itertuples()}
        seen=False
        for spec,data in ledger.items():
            if not isinstance(data,dict) or not data.get("tri") or not data.get("at"):
                continue
            try:
                item=tuple(map(int,spec.split("-")))
                stamp=datetime.fromisoformat(data["at"])
                if stamp.utcoffset() is None:
                    continue
                j,r=item
                scheduled=schedule[item]
            except (KeyError,ValueError,TypeError):
                continue
            stamp=stamp.astimezone(JST)
            if stamp.date().isoformat()!=f.stem:
                continue
            arrival=stamp.hour*60+stamp.minute+stamp.second/60
            seen=True
            for cut in cutoffs:
                matches=[mv for (j2,_),mv in schedule.items() if j==j2 and mv>=scheduled+cut]
                report[str(cut)]["comparisons"]+=len(matches)
                report[str(cut)]["logged_available"]+=sum(arrival<m for m in matches)
        if seen:
            files.append(f.stem)
    return dict(days=files,limits=report,note="Only recorded results with timezone; log completeness is unknown")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger",type=Path,default=Path("data/results_all_races.csv.gz"))
    ap.add_argument("--manifest",type=Path,default=Path(__file__).with_name("conditional_reference.json"))
    ap.add_argument("--policy",type=Path,default=Path("docs/deadline_policy_results.json"))
    ap.add_argument("--live-results",type=Path,default=Path("work/day_results"))
    for key in ("schedule","riders","ref","output"):
        ap.add_argument("--"+key,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    manifest=json.loads(a.manifest.read_text())
    policy=json.loads(a.policy.read_text())["folds"]
    races=all_races(a.ledger,a.schedule)
    iid=rider_table(a.riders)
    timing=pd.read_csv(a.schedule,usecols=KEY+["deadline"],parse_dates=["date"])
    timing["minute"]=minutes(timing.deadline)
    timing=timing.dropna(subset=["minute"])
    allfolds={}
    for fold,span in SPANS.items():
        v,_,end=span
        r=races.loc[races.date.between(v,LATER if fold=="main" else end)].reset_index(drop=True)
        p,valid=load_reference(r,a.ref/fold,manifest[fold])
        r=r.loc[valid].reset_index(drop=True)
        p=p[valid]
        y=pd.Categorical(r.tri,categories=COMBOS).codes
        riders=iid.reindex(pd.MultiIndex.from_frame(r[KEY])).fillna(0).to_numpy(int)
        allfolds[fold]={}
        for lag in (45,75):
            allfolds[fold][str(lag)]=study(r,p,y,riders,fold,span,policy[fold],lag)
            print(fold,lag,allfolds[fold][str(lag)]["chosen"],flush=True)
    pooled={}
    for lag in ("45","75"):
        pooled[lag]={}
        for mode in ("deadline","full_day"):
            pooled[lag][mode]={}
            for m in MODES:
                s=[item[lag]["tests"]["primary"][mode][m] for item in allfolds.values()]
                d=pack(*(sum(x[k] for x in s) for k in ("n","hits","spent","payout","days")))
                d["gained"]=sum(x["paired"]["gained"] for x in s)
                d["lost"]=sum(x["paired"]["lost"] for x in s)
                pooled[lag][mode][m]=d
    a.output.write_text(json.dumps(dict(folds=allfolds,pooled=pooled,arrival_audit=time_audit(a.live_results,timing)),indent=2)+"\n")
    print(pooled["45"]["deadline"],flush=True)


if __name__=="__main__":
    main()
