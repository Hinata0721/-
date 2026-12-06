"""Pre-exhibition entry-order forecast and exact 720-assignment marginal correction."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from deadline_policy_study import (COMBOS, KEY, LATER, SPANS, all_races, load_reference, make_progress,
                                   outcome, pack, replay, report, tickets)
from intraday_signal_study import effect, rider_table
from prefix_recovery_study import evaluate_pair

COURSES=np.array(list(itertools.permutations(range(6))),dtype=np.int8)
BASE_CODE=6**np.arange(5,-1,-1)
CODES=COURSES @ BASE_CODE
INDICATORS=np.eye(6,dtype=np.float32)[COURSES].reshape(-1,36)
WIDE=tuple(range(6))


def load_history(path):
    h=pd.read_csv(path,usecols=KEY+["lane","toban","course"],parse_dates=["date"])
    h=h.dropna(subset=["course"])
    h=h.loc[h.course.between(1,6)&h.lane.between(1,6)&h.toban.gt(0)].copy()
    if h.duplicated(KEY+["lane"]).any():
        raise ValueError("Duplicate historical boat entry rows")
    stats=h.groupby(KEY,sort=False).agg(count=("course","size"),unique=("course","nunique"))
    ok=stats.loc[stats["count"].eq(6)&stats.unique.eq(6)].reset_index()[KEY]
    h=h.merge(ok,on=KEY,how="inner",validate="many_to_one").sort_values(KEY+["lane"]).reset_index(drop=True)
    assert len(h)%6==0
    order=h.course.to_numpy(np.int32).reshape(-1,6)-1
    labels=h.iloc[::6][KEY].copy()
    labels["entry_target"]=np.searchsorted(CODES,order @ BASE_CODE)
    return h,labels


def prior_counts(history):
    h=history[["date","toban","lane","course"]].copy()
    h["course"]=h.course.astype(int)-1
    daily=h.groupby(["toban","lane","date","course"]).size().unstack(fill_value=0).reindex(columns=WIDE,fill_value=0)
    daily=daily.groupby(level=[0,1]).cumsum().astype(np.int32)
    return daily.reset_index().sort_values("date")


def entry_priors(races,roster,cumulative):
    """Get trailing year counts using past days only, even for same-day repeated racers."""
    n=len(races)
    query=pd.DataFrame(dict(date=np.repeat(races.date.to_numpy(),6),toban=roster.ravel(),
                            lane=np.tile(np.arange(1,7),n),row=np.arange(n*6))).sort_values("date")
    a=pd.merge_asof(query,cumulative,by=["toban","lane"],on="date",allow_exact_matches=False)
    old=query.assign(date=query.date-pd.Timedelta(days=365))
    b=pd.merge_asof(old,cumulative,by=["toban","lane"],on="date",allow_exact_matches=False)
    recent=(a[list(WIDE)].fillna(0)-b[list(WIDE)].fillna(0)).to_numpy(np.float32)
    # A modest same-lane prior: never infer a big move from just one race.
    self_course=a.lane.to_numpy()-1
    d=np.abs(self_course[:,None]-np.arange(6))
    prior=np.exp(-d).astype(np.float32)
    prior[d==0]=30.
    prior=20.*prior/prior.sum(1,keepdims=True)
    q=(recent+prior)/(recent+prior).sum(1,keepdims=True)
    return q[np.argsort(a.row.to_numpy())].reshape(n,6,6)


def assignment_logits(prior):
    lp=np.log(np.clip(prior,1e-9,1))
    return sum(lp[:,lane,COURSES[:,lane]] for lane in range(6))


def fit_temperature(prior,y,train):
    rows=np.flatnonzero(train&(y>=0))
    if len(rows)<50:
        raise ValueError("Insufficient earlier entry labels")
    lp=assignment_logits(prior[rows])
    choice=lp[np.arange(len(rows)),y[rows]]
    # The independent marginal product over-confidently favors unchanged orders.
    def nll(t):
        return float(np.mean(logsumexp(t*lp,axis=1)-t*choice))
    opt=minimize_scalar(nll,bounds=(.18,1.5),method="bounded")
    if not opt.success:
        raise ValueError("Temperature fit did not converge")
    return float(opt.x)


def forecast(p,temp):
    blocks,change=[],[]
    for a in range(0,len(p),700):
        raw=p[a:a+700]
        w=softmax(temp*assignment_logits(raw),axis=1)
        m=(w@INDICATORS).reshape(-1,6,6)
        order=np.arange(6)[None,:]
        delta=(m@np.arange(6)-order)/5
        shift=1-np.diagonal(m,axis1=1,axis2=2)
        advanced=(m*(np.arange(6)[None,None,:]<order[:,:,None])).sum(2)
        pushed=(m*(np.arange(6)[None,None,:]>order[:,:,None])).sum(2)
        inside=m[:,:,:2].sum(2)-(order<2)
        unlinked=(raw*(np.arange(6)[None,None,:]<order[:,:,None])).sum(2)
        own=np.stack((delta,advanced,pushed,inside,shift,unlinked),axis=2)
        contextual=own*(1.+4.*(1-w[:,:1,None]))
        blocks.append(np.concatenate((own,contextual),axis=2))
        change.append(1-w[:,0])
    return np.concatenate(blocks),np.concatenate(change)


def analyze(r,prior,true_entry,p,policy,span,fold):
    v,t,end=map(pd.Timestamp,span)
    cut=pd.Timestamp(policy["selection_start"])
    train=r.date.lt(cut).to_numpy()
    cal=r.date.between(cut,t,inclusive="left").to_numpy()
    test=r.date.between(t,end).to_numpy()
    late=r.date.gt(end).to_numpy() if fold=="main" else np.zeros(len(r),dtype=bool)
    temp=fit_temperature(prior,true_entry,train)
    feat,risk=forecast(prior,temp)
    y=pd.Categorical(r.tri,categories=COMBOS).codes
    base,ps,unit=tickets(p)
    q=ps.sum(1)
    pay=r.tri_pay.to_numpy()
    when=r.date.to_numpy()
    progress=make_progress(r.loc[train],r)
    pace={k:policy["policies"]["deadline_paced"][k] for k in ("threshold","pace","late")}
    def sel(mask):
        return replay(q[mask],when[mask],progress[mask],**pace)
    variants={"incumbent":base}
    beta={}
    for n,cols in (("entry_marginals",list(range(6))),
                   ("entry_with_risk",list(range(12)))):
        pp,beta[n]=effect(p,y,feat,train,cols)
        variants[n]=tickets(pp)[0]
    cv={}
    ci=sel(cal)
    for n,top in variants.items():
        h,o,c=outcome(top[cal],unit[cal],y[cal],pay[cal])
        cv[n]=report(ci,h,o,c,(t-cut).days)
    pick=max((n for n,a in cv.items() if a["roi"]>=cv["incumbent"]["roi"]),
             key=lambda n:(cv[n]["hit_rate"],cv[n]["roi"],n=="incumbent"))
    variants["validation_choice"]=variants[pick]
    blocks={}
    for name,mask,days in (("primary",test,(end-t).days+1),
                           ("later",late,(pd.Timestamp(LATER)-end).days)):
        if not mask.any():
            continue
        rows=sel(mask)
        entry=true_entry[mask][rows]
        chance=risk[mask][rows]
        valid=entry>=0
        valid_changed=entry>0
        signed=valid_changed[valid].astype(float)
        a=risk[mask][rows][valid]
        details=dict(n_known=int(valid.sum()),n_changed=int(valid_changed.sum()),
                     mean_predicted_change=float(a.mean()),brier=float(np.mean((a-signed)**2)),
                     brier_always_no_change=float(signed.mean()))
        local={}
        for k,top in variants.items():
            h,o,c=outcome(top[mask],unit[mask],y[mask],pay[mask])
            a=report(rows,h,o,c,days)
            a["changed_group"]=report(rows[valid_changed],h,o,c,days)
            a["known_straight_group"]=report(rows[entry==0],h,o,c,days)
            a["paired"]=evaluate_pair(base[mask],top[mask],y[mask],rows)
            local[k]=a
        blocks[name]=dict(models=local,entry=details)
    return dict(beta=beta,temp=temp,selected=pick,calibration=cv,tests=blocks)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger",type=Path,default=Path("data/results_all_races.csv.gz"))
    ap.add_argument("--manifest",type=Path,default=Path(__file__).with_name("conditional_reference.json"))
    ap.add_argument("--policy",type=Path,default=Path("docs/deadline_policy_results.json"))
    for k in ("schedule","riders","entry-history","ref","output"):
        ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    manifest=json.loads(a.manifest.read_text())
    fpolicy=json.loads(a.policy.read_text())["folds"]
    r=all_races(a.ledger,a.schedule)
    r=r.loc[r.date.between(SPANS["A"][0],LATER)].reset_index(drop=True)
    riders=rider_table(a.riders)
    pu=riders.reindex(pd.MultiIndex.from_frame(r[KEY])).fillna(0).to_numpy(int)
    history,actual=load_history(a.entry_history)
    lab=actual.set_index(KEY).entry_target.reindex(pd.MultiIndex.from_frame(r[KEY])).fillna(-1).to_numpy(int)
    profiles=entry_priors(r,pu,prior_counts(history))
    folds={}
    for f,span in SPANS.items():
        m=r.date.between(span[0],LATER if f=="main" else span[-1]).to_numpy()
        d=r.loc[m].reset_index(drop=True)
        p,ok=load_reference(d,a.ref/f,manifest[f])
        folds[f]=analyze(d.loc[ok].reset_index(drop=True),profiles[m][ok],lab[m][ok],p[ok],fpolicy[f],span,f)
        print(f,folds[f]["temp"],folds[f]["selected"],flush=True)
    names=list(folds["A"]["tests"]["primary"]["models"])
    pooled={}
    for name in names:
        x=[d["tests"]["primary"]["models"][name] for d in folds.values()]
        def combine(items):
            return pack(*(sum(v[k] for v in items) for k in ("n","hits","spent","payout","days")))
        w=combine(x)
        w["changed_group"]=combine([v["changed_group"] for v in x])
        w["gained"]=sum(v["paired"]["gained"] for v in x)
        w["lost"]=sum(v["paired"]["lost"] for v in x)
        pooled[name]=w
    a.output.write_text(json.dumps(dict(pooled=pooled,folds=folds),indent=2)+"\n")
    print(pooled,flush=True)


if __name__=="__main__":
    main()
