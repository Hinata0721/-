"""Offline, matched-race experiment for winner and first-two omissions in 13 tickets."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from deadline_policy_study import (
    CAP, COMBOS, KEY, SPANS, LATER, all_races, day_ledger, hindsight, outcome,
    paired_interval, make_progress, replay, report, tickets, pack,
)

LANES = np.asarray([[int(i)-1 for i in c.split("-")] for c in COMBOS])
SIZES = ((1,6),(6,5),(30,4))
CANDIDATE = (LANES[:,0].reshape(6,20)[:,0][None,:],
             LANES[:,1].reshape(30,4)[:,0].reshape(6,5),
             LANES[:,2].reshape(30,4))
PREFIX_FIRST = (None,LANES[:,0].reshape(6,20)[:,0],LANES[:,0].reshape(30,4)[:,0])
PREFIX_SECOND = (None,None,LANES[:,1].reshape(30,4)[:,0])
METHODS = ("incumbent","stage_mix","early_recalibrated","all_recalibrated","coverage_hedge","validation_choice")


def source_matrices(races, directory, folders):
    target = pd.MultiIndex.from_frame(races[KEY])
    keep = np.ones(len(races),dtype=bool)
    matrices = {}
    for family,names in folders.items():
        if not names:
            raise ValueError(f"Missing reference family: {family}")
        p = np.zeros((len(races),120),dtype=np.float32)
        for _,_,name in names:
            if Path(name).name!=name or not name.endswith(".npz"):
                raise ValueError("Invalid prediction filename")
            with np.load(directory/name,allow_pickle=False) as a:
                keys = pd.MultiIndex.from_arrays([pd.to_datetime(a["date"].astype(str),format="%Y%m%d"),
                                                  a["jcd"],a["rno"]])
                ix = keys.get_indexer(target)
                ok = ix>=0
                keep &= ok
                values = a["C"][ix[ok]].astype(np.float32)
                if values.shape[1:]!=(120,) or not np.isfinite(values).all() or (values<0).any() or (values.sum(1)<=0).any():
                    raise ValueError("Invalid reference probabilities")
                p[ok] += np.log(np.clip(values,1e-12,1))/len(names)
        matrices[family] = p
    logs = [matrices["nn"][keep],matrices["gbm"][keep]]
    return keep,softmax(.5*(logs[0]+logs[1]),axis=1),*(softmax(p,axis=1) for p in logs)


def split(p):
    z = p.reshape(-1,6,5,4).astype(float)
    pair = z.sum(3)
    win = pair.sum(2)
    return (win[:,None,:],pair/np.maximum(win[:,:,None],1e-20),
            (z/np.maximum(pair[:,:,:,None],1e-20)).reshape(-1,30,4))


def fuse(legs):
    return (legs[0].reshape(-1,6,1,1)*legs[1].reshape(-1,6,5,1)
            *legs[2].reshape(-1,6,5,4)).reshape(-1,120)


def locations(y):
    return ((np.zeros(len(y),dtype=int),y//20),(y//20,y//4%5),(y//4,y%4))


def choose_mix(a,b,y,train):
    mix = []
    for x,z,(parents,targets) in zip(a,b,locations(y)):
        ix = np.flatnonzero(train)
        pn,pg = x[ix,parents[ix],targets[ix]],z[ix,parents[ix],targets[ix]]
        options = [(float(-np.log(np.clip(w*pn+(1-w)*pg,1e-12,1)).mean()),abs(w-.5),w)
                   for w in (0.,.1,.25,.5,.75,.9,1.)]
        mix.append(min(options)[-1])
    return mix


def feature_block(k,l0,ln,lg,parents,venue,context):
    """All inputs are forecasts and known race metadata, never observed positions."""
    u,d = l0-l0.mean(1,keepdims=True),ln-lg
    d -= d.mean(1,keepdims=True)
    u = np.clip(u,-8,8)
    d = np.clip(d,-5,5)
    b = CANDIDATE[k][parents]
    onehot = np.eye(6)[b]
    dominant = np.maximum(context-.5,0.)[:,None]
    # Venue group is regularized pooled metadata, not an estimated race-day result.
    lane1_by_venue = (b==0)[...,None]*(venue[:,None,None]==np.arange(1,25)[None,None,:])
    extra = []
    if k>0:
        prev = PREFIX_FIRST[k][parents][:,None]
        extra += [(b-prev)/5,(b<prev).astype(float),(np.abs(b-prev)==1).astype(float),
                  (prev==0)*(b>=3)]
    if k>1:
        prev = PREFIX_SECOND[k][parents][:,None]
        extra += [(b-prev)/5,(b<prev).astype(float),(np.abs(b-prev)==1).astype(float)]
    stack = np.stack((u,d,d*dominant,onehot[:,:,0]*dominant,
                      u*np.clip(np.abs(d).mean(1,keepdims=True),0,2),*extra),axis=2)
    return np.concatenate((stack,onehot,lane1_by_venue),axis=2)


def fit_leg(logs, parents, y, train, venue, context, k):
    ix = np.flatnonzero(train)
    l0,ln,lg = (l[ix,parents[ix]] for l in logs)
    xx = feature_block(k,l0,ln,lg,parents[ix],venue[ix],context[ix])
    yy = y[ix]
    n = len(ix)
    reg = np.full(xx.shape[-1],.025)
    reg[:2] = .004
    row = np.arange(n)
    def loss(b):
        z = l0 + xx @ b
        p = softmax(z,axis=1)
        obj = np.mean(logsumexp(z,axis=1)-z[row,yy]) + .5*np.sum(reg*b*b)
        p[row,yy] -= 1
        grad = np.einsum("ij,ijk->k",p,xx)/n + reg*b
        return obj,grad
    opt = minimize(loss,np.zeros(xx.shape[-1]),jac=True,method="L-BFGS-B",
                   options={"maxiter":180,"ftol":1e-11})
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError(str(opt.message))
    return opt.x


def infer_leg(logs, beta, venue, context, k):
    n,g,c = logs[0].shape
    out = np.empty_like(logs[0])
    for a in range(0,n,384):
        b = min(a+384,n)
        def flatten(z):
            return z[a:b].reshape(-1,c)
        l0,ln,lg = map(flatten,logs)
        xx = feature_block(k,l0,ln,lg,np.tile(np.arange(g),b-a),
                           np.repeat(venue[a:b],g),np.repeat(context[a:b],g))
        out[a:b] = softmax(l0+xx @ beta,axis=1).reshape(b-a,g,c)
    return out


def hedge(p, first_bonus, pair_bonus):
    """Greedily add tickets with a small hedge for uncovered probable prefixes."""
    if first_bonus==pair_bonus==0:
        return tickets(p)[0]
    row = np.arange(len(p))
    w = p.reshape(-1,6,20).sum(2)*first_bonus
    f = p.reshape(-1,30,4).sum(2)*pair_bonus
    score = p.copy()
    picks = np.empty((len(p),13),dtype=int)
    for i in range(13):
        ix = np.argmax(score+np.repeat(w,20,axis=1)+np.repeat(f,4,axis=1),axis=1)
        picks[:,i] = ix
        score[row,ix] = -np.inf
        w[row,ix//20] = 0
        f[row,ix//4] = 0
    # Stakes follow confidence rank within the chosen slate, not iteration order.
    order = np.argsort(-np.take_along_axis(p,picks,axis=1),axis=1,kind="stable")
    return np.take_along_axis(picks,order,axis=1)


def misses(picks,y):
    i = picks==y[:,None]
    f = (picks//20==y[:,None]//20).any(1)
    g = (picks//4==y[:,None]//4).any(1)
    return np.where(i.any(1),3,np.where(g,2,np.where(f,1,0)))


def evaluate_pair(before,after,y,ix):
    a,b = (misses(v[ix],y[ix]) for v in (before,after))
    trans = np.zeros((4,4),dtype=int)
    np.add.at(trans,(a,b),1)
    return dict(gained=int(((a!=3)&(b==3)).sum()),lost=int(((a==3)&(b!=3)).sum()),
                cases=dict(zip(("winner_absent","pair_absent","third_absent","hit"),
                               (int(x) for x in np.bincount(b,minlength=4)))),
                order=["winner_absent","pair_absent","third_absent","hit"],
                transitions=trans.tolist())


def analyze(r,p,n,g,span,folddoc,fold):
    v,t,end = map(pd.Timestamp,span)
    cal_begin = pd.Timestamp(folddoc["selection_start"])
    date = r.date.to_numpy()
    train=r.date.lt(cal_begin).to_numpy()
    cal=r.date.between(cal_begin,t,inclusive="left").to_numpy()
    test=r.date.between(t,end).to_numpy()
    late=r.date.gt(end).to_numpy() if fold=="main" else np.zeros(len(r),bool)
    if not all(x.any() for x in (train,cal,test)):
        raise ValueError("Missing training or evaluation block")
    y = pd.Categorical(r.tri,categories=COMBOS).codes
    pay = r.tri_pay.to_numpy()
    live = folddoc["policies"]["deadline_paced"]
    args = {k:live[k] for k in ("threshold","pace","late")}
    progress = make_progress(r.loc[train],r)
    base_top,ps,units = tickets(p)
    mass = ps.sum(1)
    def select(mask,mode):
        return hindsight(mass[mask],date[mask]) if mode=="full_day" else replay(mass[mask],date[mask],progress[mask],**args)
    legs,nn,gbm = map(split,(p,n,g))
    context = legs[0].max(2).ravel()
    venue = r.jcd.to_numpy()
    pool_weights = choose_mix(nn,gbm,y,train)
    pool = fuse([w*u+(1-w)*v for u,v,w in zip(nn,gbm,pool_weights)])
    fitted, coef = [], []
    for k,(a,b,c,loc) in enumerate(zip(legs,nn,gbm,locations(y))):
        logs = [np.log(np.clip(z,1e-12,1)) for z in (a,b,c)]
        parents,targets=loc
        beta = fit_leg(logs,parents,targets,train,venue,context,k)
        coef.append(beta.tolist())
        fitted.append(infer_leg(logs,beta,venue,context,k))
    early = fuse((fitted[0],fitted[1],legs[2]))
    full = fuse(fitted)
    slates = {"incumbent":base_top,
              **{k:tickets(q)[0] for k,q in (("stage_mix",pool),("early_recalibrated",early),("all_recalibrated",full))}}
    dist = {"incumbent":p,"stage_mix":pool,"early_recalibrated":early,"all_recalibrated":full}
    ci = select(cal,"deadline")
    cvdays = (t-cal_begin).days
    h0,o0,c0 = outcome(base_top,units,y,pay)
    incumbent_cv = report(ci,h0[cal],o0[cal],c0[cal],cvdays)
    hedge_candidates = []
    for wf,wp in ((0.,0.),(.015,0.),(0.,.035),(.015,.035),(.035,.07),(.06,.10)):
        s = hedge(p[cal],wf,wp)
        hit,ret,cost = outcome(s,units[cal],y[cal],pay[cal])
        q = report(ci,hit,ret,cost,cvdays)
        hedge_candidates.append(dict(first=wf,pair=wp,metrics=q))
    # Freeze only settings that did not reduce return on the preceding calibration window.
    bonus = max((a for a in hedge_candidates if a["metrics"]["roi"]>=incumbent_cv["roi"]),
                key=lambda a:(a["metrics"]["hit_rate"],a["metrics"]["roi"],-a["first"]-a["pair"]))
    slates["coverage_hedge"] = hedge(p,bonus["first"],bonus["pair"])
    dist["coverage_hedge"] = p
    cal_grid = {}
    for name,slate in slates.items():
        h,o,c=outcome(slate[cal],units[cal],y[cal],pay[cal])
        cal_grid[name]=report(ci,h,o,c,cvdays)
    chosen=max((k for k in cal_grid if cal_grid[k]["roi"]>=incumbent_cv["roi"]),
               key=lambda k:(cal_grid[k]["hit_rate"],cal_grid[k]["roi"],k=="incumbent"))
    slates["validation_choice"]=slates[chosen]
    dist["validation_choice"]=dist[chosen]
    blocks={}
    for label, mask, nd in (("primary",test,(end-t).days+1),
                             ("later",late,(pd.Timestamp(LATER)-end).days)):
        if not mask.any():
            continue
        block={}
        for mode in ("deadline","full_day"):
            ix=select(mask,mode)
            data={}
            before=day_ledger(ix,date[mask],h0[mask],o0[mask],c0[mask])
            for name,slate in slates.items():
                h,o,c=outcome(slate[mask],units[mask],y[mask],pay[mask])
                record=report(ix,h,o,c,nd)
                record["paired_tickets"]=evaluate_pair(base_top[mask],slate[mask],y[mask],ix)
                record["paired_ci"]=paired_interval(before,day_ledger(ix,date[mask],h,o,c))
                record["logloss_all_races"]=float(-np.log(np.clip(dist[name][mask,y[mask]],1e-12,1)).mean())
                data[name]=record
            block[mode]=data
        blocks[label]=block
    return dict(train_dates=[str(v.date()),str((cal_begin-pd.Timedelta(days=1)).date())],
                train=int(train.sum()),calibration=int(cal.sum()),pool_nn_weights=pool_weights,
                coefficients=coef,hedge_candidates=hedge_candidates,hedge=dict(first=bonus["first"],pair=bonus["pair"]),
                chosen=chosen,calibration_metrics=cal_grid,tests=blocks)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger",type=Path,default=Path("data/results_all_races.csv.gz"))
    ap.add_argument("--manifest",type=Path,default=Path(__file__).with_name("conditional_reference.json"))
    ap.add_argument("--policy",type=Path,default=Path("docs/deadline_policy_results.json"))
    for arg in ("schedule","ref","output"):
        ap.add_argument("--"+arg,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    manifest=json.loads(a.manifest.read_text())
    frozen=json.loads(a.policy.read_text())["folds"]
    races=all_races(a.ledger,a.schedule)
    result={}
    for f,span in SPANS.items():
        r=races.loc[races.date.between(span[0],LATER if f=="main" else span[-1])].reset_index(drop=True)
        ok,p,n,g=source_matrices(r,a.ref/f,manifest[f])
        result[f]=analyze(r.loc[ok].reset_index(drop=True),p,n,g,span,frozen[f],f)
        print(f,"chosen",result[f]["chosen"],result[f]["pool_nn_weights"],flush=True)
    pooled={}
    for mode in ("deadline","full_day"):
        pooled[mode]={}
        for name in METHODS:
            s=[f["tests"]["primary"][mode][name] for f in result.values()]
            q=pack(*(sum(v[k] for v in s) for k in ("n","hits","spent","payout","days")))
            q["gained"]=sum(v["paired_tickets"]["gained"] for v in s)
            q["lost"]=sum(v["paired_tickets"]["lost"] for v in s)
            q["misses"]={k:sum(v["paired_tickets"]["cases"][k] for v in s)
                         for k in ("winner_absent","pair_absent","third_absent")}
            pooled[mode][name]=q
    a.output.write_text(json.dumps(dict(folds=result,pooled=pooled),indent=2)+"\n")
    print(pooled["deadline"],flush=True)


if __name__=="__main__":
    main()
