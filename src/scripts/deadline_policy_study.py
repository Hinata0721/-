"""Offline historical deadline replay. It never reads future race scores in selection."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

KEY = ["date", "jcd", "rno"]
COMBOS = ["-".join(map(str,p)) for p in itertools.permutations(range(1,7),3)]
SPANS = {"A":("2024-07-01","2025-01-01","2025-06-30"),
         "B":("2025-01-01","2025-07-01","2025-12-31"),
         "main":("2025-07-01","2026-01-01","2026-10-18")}
CAP, HIT_GOAL, RETURN_GOAL = 18,.87,.88
LATER = "2026-11-30"
METHODS = ("offline_top18","deadline_static","deadline_paced","rolling_paced","paced_hit_model",
           "paced_joint_model","paced_with_stake")


def load_reference(races, directory, manifest):
    target = pd.MultiIndex.from_frame(races[KEY])
    mask = np.ones(len(races),dtype=bool)
    q = np.zeros((len(races),120),dtype=np.float32)
    for kind in ("nn","gbm"):
        files = manifest[kind]
        if not files:
            raise ValueError("Missing references for "+kind)
        for _,_,name in files:
            if Path(name).name != name or not name.endswith(".npz"):
                raise ValueError("Invalid archive filename")
            with np.load(directory/name,allow_pickle=False) as d:
                keys = pd.MultiIndex.from_arrays([pd.to_datetime(d["date"].astype(str),format="%Y%m%d"),
                                                  d["jcd"],d["rno"]])
                ix = keys.get_indexer(target)
                ok = ix>=0
                mask &= ok
                p = d["C"][ix[ok]].astype(np.float32)
                if p.shape[1:] != (120,) or not np.isfinite(p).all() or (p<0).any() or (p.sum(1)<=0).any():
                    raise ValueError("Invalid probabilities in "+name)
                q[ok] += np.log(np.clip(p,1e-12,1)) * (.5/len(files))
    q -= q.max(axis=1,keepdims=True)
    np.exp(q,out=q)
    q /= q.sum(axis=1,keepdims=True)
    return q, mask


def minutes(values):
    hm = values.astype("string").str.extract(r"^(\d{1,2}):(\d{2})$")
    h,m = (pd.to_numeric(hm[i],errors="coerce") for i in (0,1))
    return (h*60+m).where(h.between(0,23)&m.between(0,59)).astype(float)


def all_races(ledger,schedule):
    data = pd.read_csv(ledger,usecols=KEY+["wind","tri","tri_pay"],parse_dates=["date"])
    times = pd.read_csv(schedule,usecols=KEY+["deadline"],parse_dates=["date"])
    times["minute"] = minutes(times.deadline)
    times = times.dropna(subset=["minute"])
    if times.duplicated(KEY).any():
        raise ValueError("Duplicate race deadlines")
    data = data.loc[data.wind.between(0,4)&data.tri_pay.gt(0)&data.tri.isin(COMBOS)]
    return data.merge(times[KEY+["minute"]],on=KEY,how="inner",validate="one_to_one"
                      ).sort_values(["date","minute","jcd","rno"]).reset_index(drop=True)


def tickets(p):
    top = np.argsort(-p,axis=1,kind="stable")[:,:13]
    score = np.take_along_axis(p,top,axis=1).astype(float)
    w = score**2
    units = np.maximum(1,np.floor(36*w/w.sum(1,keepdims=True)+.5)).astype(int)
    return top,score,units


def realloc(score, units, exponent):
    """Exactly match the total cost of each original race, keeping 13 positive stakes."""
    remain = units.sum(1)-score.shape[1]
    w = score**exponent
    want = remain[:,None]*w/w.sum(1,keepdims=True)
    whole = np.floor(want).astype(int)
    more = np.argsort(whole-want,axis=1,kind="stable").argsort(axis=1,kind="stable")
    return 1+whole+(more<(remain-whole.sum(1))[:,None])


def outcome(top, units, y, pay):
    correct = top==y[:,None]
    return correct.any(1),(units*correct).sum(1)*pay,units.sum(1)*100


def gap_profile(top, full_score, labels, ix, block):
    combos = np.array([list(map(int,c.split("-"))) for c in COMBOS])
    truth = combos[labels[ix]]
    options = combos[top[ix]]
    good = (top[ix]==labels[ix,None]).any(1)
    winner_in = (options[:,:,0]==truth[:,None,0]).any(1)
    pair_in = (options[:,:,:2]==truth[:,None,:2]).all(2).any(1)
    ordered = np.argsort(-full_score[ix],axis=1,kind="stable")
    place = np.argmax(ordered==labels[ix,None],axis=1)+1
    return dict(winner_absent=int((~good & ~winner_in).sum()),
                first_two_absent=int((~good & winner_in & ~pair_in).sum()),
                third_absent=int((~good & pair_in).sum()),
                rank14to18=int(((place>=14)&(place<=18)).sum()),
                rank19to30=int(((place>=19)&(place<=30)).sum()),
                extra_hits_for_goal=max(0,int(np.ceil(HIT_GOAL*block["n"])-block["hits"])),
                extra_return_for_goal=max(0.,RETURN_GOAL*block["spent"]-block["payout"]))


def pack(n,hits,spent,payout,days):
    return dict(n=int(n),hits=int(hits),spent=float(spent),payout=float(payout),days=int(days),
                per_day=n/days,hit_rate=float(hits/n) if n else None,roi=float(payout/spent) if spent else None)


def report(ix,hit,returned,cost,days):
    return pack(len(ix),hit[ix].sum(),cost[ix].sum(),returned[ix].sum(),days)


def slices(dates):
    idx = np.r_[0,np.flatnonzero(dates[1:]!=dates[:-1])+1,len(dates)]
    return list(zip(idx[:-1],idx[1:]))


def hindsight(q, dates):
    return np.concatenate([np.arange(a,b)[np.argsort(-q[a:b],kind="stable")[:CAP]]
                           for a,b in slices(dates)])


def replay(q, dates, progress, threshold, pace, late):
    """Only current information and already-accepted count determine acceptance."""
    z = q + pace*progress + late*progress**4
    selected = []
    for a,b in slices(dates):
        cursor = a
        for k in range(CAP):
            match = np.flatnonzero(z[cursor:b]>=threshold+pace*k/CAP)
            if len(match)==0:
                break
            cursor += int(match[0])
            selected.append(cursor)
            cursor += 1
    return np.asarray(selected,dtype=np.int64)


def make_progress(earlier, upcoming):
    tick = np.sort(earlier.minute.to_numpy())
    if len(tick)==0:
        raise ValueError("Earlier race schedule sample is empty")
    return np.searchsorted(tick,upcoming.minute.to_numpy(),side="right")/len(tick)


def rolling_percentile(q, dates, days=28):
    """Normalize a day's scores against preceding dates, never the current day."""
    out = np.zeros(len(q),dtype=float)
    groups = slices(dates)
    for a,b in groups:
        start = np.searchsorted(dates,dates[a]-np.timedelta64(days,"D"))
        past = np.sort(q[start:a])
        if len(past)==0:
            out[a:b] = .5
            continue
        out[a:b] = (np.searchsorted(past,q[a:b],side="right")+.5)/(len(past)+1)
    return out


def design(p, scores, races):
    byfirst = p.reshape(-1,6,20).sum(2)
    h = -np.sum(p*np.log(np.maximum(p,1e-12)),axis=1)
    w = np.sort(byfirst,axis=1)[:,::-1]
    flat = np.sort(p,axis=1)[:,::-1]
    return np.column_stack((scores.sum(1),scores[:,[0,1,2,5,9,11,12]],
          flat[:,12]-flat[:,13],flat[:,:6].sum(1),flat[:,:24].sum(1),
          h,byfirst,w[:,0]-w[:,1],races.minute.to_numpy()/1440,
          races.rno.to_numpy()/12,np.eye(25)[races.jcd.to_numpy()]))


def score_models(p, scores, races, hit, returned, cost, train):
    x = design(p,scores,races)
    settings = dict(max_iter=110,max_leaf_nodes=12,learning_rate=.045,l2_regularization=4.,min_samples_leaf=140)
    h = HistGradientBoostingClassifier(**settings).fit(x[train],hit[train])
    v = HistGradientBoostingRegressor(**settings).fit(x[train],np.clip(returned[train]/cost[train],0,3))
    return h.predict_proba(x)[:,1],v.predict(x)


def pick_policy(q,dates,progress,hit,returned,cost,days,paces,lates):
    choices = []
    for p,l in itertools.product(paces,lates):
        # Include low cutoffs so the cap is reachable even on low-score days.
        z = q+p*progress+l*progress**4
        thresholds = np.unique(np.r_[np.quantile(z,np.linspace(.5,.96,29)),z.min()-p-.001])
        for threshold in thresholds:
            ix = replay(q,dates,progress,threshold,p,l)
            stats = report(ix,hit,returned,cost,days)
            if stats["n"]:
                choices.append(dict(threshold=float(threshold),pace=p,late=l,metrics=stats))
    if not choices:
        raise ValueError("No valid replay policies")
    def key(c):
        s = c["metrics"]
        goal = max((HIT_GOAL-s["hit_rate"])/HIT_GOAL,(RETURN_GOAL-s["roi"])/RETURN_GOAL)
        return max(17.5-s["per_day"],0),goal,-s["hit_rate"],-s["roi"],-s["per_day"]
    return min(choices,key=key)


def day_ledger(ix, dates, hit, returned, cost):
    d = pd.DataFrame({"date":dates[ix],"n":1,"hits":hit[ix].astype(int),
                      "spent":cost[ix],"payout":returned[ix]})
    return d.groupby("date").sum()


def paired_interval(base, other, seed=20261206):
    aligned = base.join(other,how="outer",lsuffix="_base",rsuffix="_candidate").fillna(0)
    fields = list(aligned.columns)
    a = aligned.to_numpy()
    rng = np.random.default_rng(seed)
    x = a[rng.integers(0,len(a),size=(2500,len(a)))].sum(1)
    def calc(data):
        n,h,c,r,N,H,C,R = [data[...,fields.index(k)] for k in
            ("n_base","hits_base","spent_base","payout_base","n_candidate","hits_candidate",
             "spent_candidate","payout_candidate")]
        return np.stack((H/N-h/n,R/C-r/c),axis=-1)
    return dict(delta=calc(a.sum(0)).tolist(),ci95=np.quantile(calc(x),[.025,.975],axis=0).T.tolist(),
                fields=["hit_rate","roi"],resampled_days=len(a))


def replay_fold(r,p,span,fold):
    v,t,end = map(pd.Timestamp,span)
    cal_begin = v+pd.Timedelta(days=int(.60*(t-v).days))
    train = r.date.lt(cal_begin).to_numpy()
    cal = r.date.between(cal_begin,t,inclusive="left").to_numpy()
    test = r.date.between(t,end).to_numpy()
    later = r.date.gt(end).to_numpy() if fold=="main" else np.zeros(len(r),bool)
    if not all(z.any() for z in (train,cal,test)):
        raise ValueError("Empty chronological block for "+fold)
    top,ps,stakes = tickets(p)
    y = pd.Categorical(r.tri,categories=COMBOS).codes
    pay = r.tri_pay.to_numpy()
    hit,ret,cost = outcome(top,stakes,y,pay)
    hitp,retp = score_models(p,ps,r,hit,ret,cost,train)
    m = ps.sum(1)
    score = dict(deadline_static=m,deadline_paced=m,paced_hit_model=hitp,
                 paced_joint_model=hitp+.18*retp)
    dates = r.date.to_numpy()
    score["rolling_paced"] = rolling_percentile(m,dates)
    progress = make_progress(r.loc[train],r)
    cal_days = int((t-cal_begin).days)
    res = dict(validation_start=str(v.date()),selection_start=str(cal_begin.date()),
        test_start=str(t.date()),test_end=str(end.date()),
        n_train=int(train.sum()),n_cal=int(cal.sum()),n_test=int(test.sum()),policies={},tests={},diagnostics={},paired_vs_static={})
    for name,q in score.items():
        static = name=="deadline_static"
        opt = pick_policy(q[cal],dates[cal],progress[cal],hit[cal],ret[cal],cost[cal],cal_days,
                          (0.,) if static else (.035,.07,.12),
                          (0.,) if static else (.015,.035))
        res["policies"][name]=opt
    # Estimate the weight's effect without changing the policy or the race's total stake.
    base = res["policies"]["deadline_paced"]
    fixed = replay(m[cal],dates[cal],progress[cal],**{k:base[k] for k in ("threshold","pace","late")})
    stake_cal = []
    for b in ("incumbent",.5,1.,1.5,2.,2.5,3.):
        u = stakes if b=="incumbent" else realloc(ps,stakes,b)
        _,rr,cc = outcome(top,u,y,pay)
        result = report(fixed,hit[cal],rr[cal],cc[cal],cal_days)
        stake_cal.append(dict(power=b,metrics=result))
    best = max(stake_cal,key=lambda x:x["metrics"]["roi"])
    b = best["power"]
    u = stakes if b=="incumbent" else realloc(ps,stakes,b)
    _,r2,c2 = outcome(top,u,y,pay)
    res["stake"] = dict(chosen=b,search=stake_cal)
    for label, ok, nd in (("primary",test,int((end-t).days+1)),
                         ("later",later,int((pd.Timestamp(LATER)-end).days))):
        if not ok.any():
            continue
        block = {}
        hi = hindsight(m[ok],dates[ok])
        block["offline_top18"] = report(hi,hit[ok],ret[ok],cost[ok],nd)
        diag,ledgers = {},{}
        for name,q in score.items():
            opt = res["policies"][name]
            ix = replay(q[ok],dates[ok],progress[ok],**{k:opt[k] for k in ("threshold","pace","late")})
            block[name] = report(ix,hit[ok],ret[ok],cost[ok],nd)
            ledgers[name] = day_ledger(ix,dates[ok],hit[ok],ret[ok],cost[ok])
            if name=="deadline_paced":
                block["paced_with_stake"] = report(ix,hit[ok],r2[ok],c2[ok],nd)
                ledgers["paced_with_stake"] = day_ledger(ix,dates[ok],hit[ok],r2[ok],c2[ok])
            if name in ("deadline_static","deadline_paced","rolling_paced","paced_joint_model"):
                diag[name] = gap_profile(top[ok],p[ok],y[ok],ix,block[name])
        res["tests"][label]=block
        res["diagnostics"][label]=diag
        ref = ledgers["deadline_static"]
        res["paired_vs_static"][label]={n:paired_interval(ref,x) for n,x in ledgers.items()
                                       if n!="deadline_static"}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger",type=Path,default=Path("data/results_all_races.csv.gz"))
    for k in ("schedule","ref","output"):
        ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--manifest",type=Path,default=Path(__file__).with_name("conditional_reference.json"))
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    main_rows = all_races(args.ledger,args.schedule)
    manifest = json.loads(args.manifest.read_text())
    folds = {}
    for f,span in SPANS.items():
        v,_,end=span
        rows=main_rows.loc[main_rows.date.between(v,LATER if f=="main" else end)].reset_index(drop=True)
        p, ok = load_reference(rows,args.ref/f,manifest[f])
        if not ok.any():
            raise ValueError("No shared rows for "+f)
        out=replay_fold(rows.loc[ok].reset_index(drop=True),p[ok],span,f)
        out["coverage"]={"joined":len(rows),"with_reference":int(ok.sum())}
        folds[f]=out
        print(f, {k:(round(a["per_day"],2),round(a["hit_rate"]*100,2),round(a["roi"]*100,2))
                  for k,a in out["tests"]["primary"].items()},flush=True)
    pooled = {}
    for k in METHODS:
        ms = [f["tests"]["primary"][k] for f in folds.values()]
        pooled[k] = pack(*(sum(m[j] for m in ms) for j in ("n","hits","spent","payout","days")))
    args.output.write_text(json.dumps(dict(folds=folds,pooled=pooled),indent=2)+"\n")


if __name__=="__main__":
    main()
