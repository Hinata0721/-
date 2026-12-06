"""Offline change to ticket count only; race selection and probability model stay fixed."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deadline_policy_study import (COMBOS, KEY, LATER, SPANS, all_races, day_ledger, hindsight,
                                   load_reference, make_progress, outcome, pack, paired_interval,
                                   pick_policy, replay, report, tickets)
from deadline_live_audit import eligible, last_log

COUNTS = (8,9,10,11,12,13,14,15,16,17,18,19,20,22,24,26,28,30)
PRODUCED = ("fixed_deadline","fixed_full_day","reselect9_deadline","reselect9_full_day")


def allocation(prob, base, count):
    """Integer proportional distribution with one reserved unit for every ticket."""
    if count==13:
        return base
    if count<1 or count>prob.shape[1] or np.any(base.sum(1)<count):
        raise ValueError("Cannot allocate this ticket count")
    p=prob[:,:count]**2
    x=(base.sum(1)-count)[:,None]*p/p.sum(1,keepdims=True)
    fl=np.floor(x).astype(int)
    o=np.argsort(fl-x,axis=1,kind="stable").argsort(axis=1,kind="stable")
    return 1+fl+(o<(base.sum(1)-count-fl.sum(1))[:,None])


def hybrid(threshold, discarded_mass, original, cut):
    use9=discarded_mass<=threshold if threshold is not None else np.zeros(len(discarded_mass),dtype=bool)
    return use9,tuple(np.where(use9,a,b) for a,b in zip(cut,original))


def calibrate_hybrid(ix, risk, original, cut, days):
    orig=report(ix,*original,days)
    choices=[None]+list(np.quantile(risk[ix], [.025,.05,.1,.15,.2,.3,.4,.5]))
    rows=[]
    for t in choices:
        use,oc=hybrid(t,risk,original,cut)
        a=report(ix,*oc,days)
        rows.append(dict(threshold=float(t) if t is not None else None,
                         shortened=int(use[ix].sum()),metrics=a))
    accepted=[x for x in rows if x["metrics"]["hit_rate"]>=orig["hit_rate"]-.005
              and x["metrics"]["roi"]>=orig["roi"]]
    return max(accepted,key=lambda x:(x["shortened"],x["metrics"]["roi"])),rows


def evaluate(r,p,policy,span,fold):
    v,t,end=map(pd.Timestamp,span)
    cut=pd.Timestamp(policy["selection_start"])
    train=r.date.lt(cut).to_numpy()
    cal=r.date.between(cut,t,inclusive="left").to_numpy()
    test=r.date.between(t,end).to_numpy()
    late=r.date.gt(end).to_numpy() if fold=="main" else np.zeros(len(r),dtype=bool)
    dates=r.date.to_numpy()
    progress=make_progress(r.loc[train],r)
    pace={k:policy["policies"]["deadline_paced"][k] for k in ("threshold","pace","late")}
    baseline,ps,base=tickets(p)
    ranks=np.argsort(-p,axis=1,kind="stable")[:,:max(COUNTS)]
    x=np.take_along_axis(p,ranks,axis=1).astype(float)
    assert np.array_equal(baseline,ranks[:,:13])
    conf=x[:,:13].sum(1)
    conf9=x[:,:9].sum(1)
    y=pd.Categorical(r.tri,categories=COMBOS).codes
    if (y<0).any():
        raise ValueError("Unknown result")
    pay=r.tri_pay.to_numpy()
    o13=outcome(baseline,base,y,pay)
    all_out={k:outcome(ranks[:,:k],allocation(x,base,k),y,pay) for k in COUNTS}
    trim={k:outcome(ranks[:,:k],base[:,:k],y,pay) for k in COUNTS if k<=13}
    new9=pick_policy(conf9[cal],dates[cal],progress[cal],*(q[cal] for q in all_out[9]),
                     (t-cut).days,(.035,.07,.12),(.015,.035))
    pace9={k:new9[k] for k in ("threshold","pace","late")}
    risk=conf-conf9
    cv_ix=replay(conf[cal],dates[cal],progress[cal],**pace)
    gate,hybrid_search=calibrate_hybrid(cv_ix,risk[cal],tuple(q[cal] for q in o13),
                                       tuple(q[cal] for q in trim[9]),(t-cut).days)
    use,hyb=hybrid(gate["threshold"],risk,o13,trim[9])
    blocks={}
    for name,mask,days in (("primary",test,(end-t).days+1),
                           ("later",late,(pd.Timestamp(LATER)-end).days)):
        if not mask.any():
            continue
        sel={"fixed_deadline":replay(conf[mask],dates[mask],progress[mask],**pace),
             "fixed_full_day":hindsight(conf[mask],dates[mask]),
             "reselect9_deadline":replay(conf9[mask],dates[mask],progress[mask],**pace9),
             "reselect9_full_day":hindsight(conf9[mask],dates[mask])}
        d={}
        for mode,xi in sel.items():
            counts=(9,) if mode.startswith("reselect9") else COUNTS
            items={}
            for k in counts:
                yk,gk,ck=(o[mask] for o in all_out[k])
                item=report(xi,yk,gk,ck,days)
                if k in trim:
                    item["unchanged_retained_stakes"]=report(xi,*(o[mask] for o in trim[k]),days)
                if k==9 and mode.startswith("fixed"):
                    item["paired_9_vs_13"]=paired_interval(
                        day_ledger(xi,dates[mask],*(a[mask] for a in o13)),
                        day_ledger(xi,dates[mask],yk,gk,ck))
                items[str(k)]=item
            d[mode]=items
        for mode in ("fixed_deadline","fixed_full_day"):
            ix=sel[mode]
            b=report(ix,*(x[mask] for x in hyb),days)
            b["shortened"]=int(use[mask][ix].sum())
            d[mode]["hybrid9_or_13"]=b
        blocks[name]=d
    return dict(policy9=new9,hybrid_gate=gate,hybrid_search=hybrid_search,blocks=blocks)


def live_tiny(path,log):
    r=pd.read_csv(path,usecols=KEY+["tri","tri_pay"])
    r=r.loc[r.tri.isin(COMBOS)&r.tri_pay.gt(0)].set_index(KEY,verify_integrity=True)
    kept=last_log(log.read_text().splitlines(),"2026-12-04","2026-12-05",300)
    ordered=[]
    for k,row in kept.items():
        if k in r.index and eligible(row) and row["state"]=="bet" and len(row.get("stakes") or [])==13:
            ordered.append((row,r.loc[k]))
    result={}
    for count in (9,10,11,12,13):
        stats=[]
        for l,d in ordered:
            pred=l["combos"][:count]
            i=pred.index(d.tri) if d.tri in pred else -1
            st=l["stakes"][:count]
            stats.append((i>=0, sum(st), d.tri_pay*st[i]/100 if i>=0 else 0.))
        result[str(count)]=pack(len(stats),sum(a for a,_,_ in stats),sum(b for _,b,_ in stats),
                               sum(c for _,_,c in stats),2)
    return result


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--ledger",type=Path,default=Path("data/results_all_races.csv.gz"))
    a.add_argument("--policy",type=Path,default=Path("docs/deadline_policy_results.json"))
    a.add_argument("--manifest",type=Path,default=Path(__file__).with_name("conditional_reference.json"))
    a.add_argument("--dec-results",type=Path)
    a.add_argument("--log",type=Path,default=Path("work/live_log.jsonl"))
    for arg in ("schedule","ref","output"):
        a.add_argument("--"+arg,type=Path,required=True)
    args=a.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    r=all_races(args.ledger,args.schedule)
    policy=json.loads(args.policy.read_text())["folds"]
    manifest=json.loads(args.manifest.read_text())
    ff={}
    for f,t in SPANS.items():
        rr=r.loc[r.date.between(t[0],LATER if f=="main" else t[-1])].reset_index(drop=True)
        p,ok=load_reference(rr,args.ref/f,manifest[f])
        ff[f]=evaluate(rr.loc[ok].reset_index(drop=True),p[ok],policy[f],t,f)
        print(f,flush=True)
    def pool(items):
        return pack(*(sum(o[k] for o in items) for k in ("n","hits","spent","payout","days")))
    pooled={}
    for mode in PRODUCED:
        pooled[mode]={}
        for k in ff["A"]["blocks"]["primary"][mode]:
            scores=[d["blocks"]["primary"][mode][k] for d in ff.values()]
            row=pool(scores)
            if "shortened" in scores[0]:
                row["shortened"]=sum(z["shortened"] for z in scores)
            if "unchanged_retained_stakes" in scores[0]:
                row["unchanged_retained_stakes"]=pool([z["unchanged_retained_stakes"] for z in scores])
            pooled[mode][k]=row
    res=dict(pooled=pooled,folds=ff)
    if args.dec_results:
        res["live_log_subset_24"]=live_tiny(args.dec_results,args.log)
    args.output.write_text(json.dumps(res,indent=2)+"\n")
    print({k:(a["hit_rate"],a["roi"]) for k,a in pooled["fixed_deadline"].items()},flush=True)


if __name__=="__main__":
    main()
