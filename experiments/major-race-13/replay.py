#!/usr/bin/env python3
"""Offline 13-exact-order study. Pre-race B/K features from the stage study."""
import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

TRI=np.array(list(permutations(range(6),3)))
INDEX={tuple(t):i for i,t in enumerate(TRI)}
BUILD=("2024","2025")
FINAL="2026"
FORMS=("natw","nat2","localw","local2","motor2","boat2","recent_win",
       "recent_top3","past_st","venue_form","motor_recent","meet_form")
NAMES=["structure","previous","field","recent","field_pairs","recent_pairs","blend"]
def feature_rows(r,depth):
    compact=[]
    for i,b in enumerate(r["b"],1):
        l=b["lane"]
        if l!=i: raise ValueError("expected 6 frames in order")
        g,s,v,t=r["grade"],r["phase"],r["jcd"],r["tag"]
        row={f"l{l}":1,f"v{v}/l{l}":1,f"g{g}/l{l}":1,f"s{s}/l{l}":1,
             f"g{g}/s{s}/l{l}":1,f"t{t}/s{s}/l{l}":1}
        for pack in b["f"][:min(depth,3)]:
            row.update({k:float(x) for k,x in pack.items() if np.isfinite(float(x))})
        compact.append(row)
    if len(compact)!=6: raise ValueError("expected 6 frames")
    if depth>=3:
        keys=FORMS if depth==4 else ("natw","localw","motor2","boat2","recent_win","past_st","meet_form")
        for k in keys:
            q=np.asarray([row.get(k,0.) for row in compact])
            for i,row in enumerate(compact):
                row[k+"_rel"]=q[i]-q.mean()
                if depth==4:
                    l=i+1
                    row[f"{k}/l{l}"]=q[i]-q.mean()
                    row[k+"_lead"]=q[i]-max(np.delete(q,i))
        if depth==4:
            for i,row in enumerate(compact):
                others=[x for i2,x in enumerate(compact) if i2!=i]
                row["comp_natw"]=max(o["natw"] for o in others)-row["natw"]
                row[f"inside_power/l{i+1}"]=max((o["natw"] for o in compact[:i]),default=row["natw"])-row["natw"]
    return compact

def labels(r):
    return tuple(int(z)-1 for z in r["finish"].split("-"))

def probabilities(logs):
    # Three different calibrated scores. Mask already selected frames.
    logs=np.asarray(logs)
    w=np.exp(logs-logs.max(axis=2,keepdims=True)).clip(1e-10)
    w/=w.sum(axis=2,keepdims=True)
    p,q,z=w
    a,b,c=TRI.T
    result=p[:,a]*q[:,b]/(1-q[:,a])*z[:,c]/(1-z[:,a]-z[:,b])
    return result/result.sum(axis=1,keepdims=True)

def fit_rank(train, target, depth, c=1., decay=1., export=None):
    vec=DictVectorizer()
    x=vec.fit_transform([f for r in train for f in feature_rows(r,depth)])
    z=vec.transform([f for r in target for f in feature_rows(r,depth)])
    rank=np.asarray([labels(r) for r in train],dtype=int)
    include=np.ones((len(train),6),bool)
    maxdate=np.datetime64(max(r["day"] for r in train))
    age=(maxdate-np.array([r["day"] for r in train],dtype="datetime64[D]")).astype(float)
    weights=np.broadcast_to((decay**(age/365.25))[:,None],include.shape)
    out=[]; coefficients=[]; intercept=[]
    for i in range(3):
        y=np.zeros_like(include,dtype=int)
        y[np.arange(len(rank)),rank[:,i]]=1
        m=LogisticRegression(max_iter=260,C=c,solver="lbfgs",tol=.0003)
        m.fit(x[include.ravel()],y[include],sample_weight=weights[include])
        out.append(m.decision_function(z).reshape(len(target),6))
        coefficients.append(m.coef_[0].tolist()); intercept.append(float(m.intercept_[0]))
        include[np.arange(len(rank)),rank[:,i]]=False
    if export is not None:
        export.update(depth=depth,columns=vec.get_feature_names_out().tolist(),coef=coefficients,intercept=intercept)
    return probabilities(out)

def pair_calibrate(train,p,shrink=95):
    # Smoothed triple-specific tilts relative to the learned baseline; train only.
    n=len(train)
    fitted=p[:n]
    actual=np.array([INDEX[labels(r)] for r in train])
    base=np.bincount(actual,minlength=120)
    exp=fitted.sum(axis=0)
    global_tilt=(base+shrink/120)/(exp+shrink/120)
    categories=[r["jcd"] for r in train]
    effects={}
    for cat in set(categories):
        mask=np.array([x==cat for x in categories])
        expected=fitted[mask].sum(axis=0)
        observed=np.bincount(actual[mask],minlength=120)
        effects[cat]=(observed+shrink*exp/n*global_tilt)/(expected+shrink*exp/n)
    return global_tilt,effects

def models(train,test,only=None):
    choices={}
    need=set(only or NAMES)
    if "structure" in need: choices["structure"]=fit_rank(train,test,0)
    if "previous" in need: choices["previous"]=fit_rank(train,test,3)
    for name,c,decay in (("field",.28,1.),("recent",.75,.64)):
        if not ({name,name+"_pairs","blend"}&need): continue
        p=fit_rank(train,train+test,4,c,decay)
        n=len(train)
        choices[name]=p[n:]
        glob,effects=pair_calibrate(train,p)
        tilt=np.array([effects.get(r["jcd"],glob) for r in test])
        v=p[n:]*np.sqrt(tilt)
        choices[name+"_pairs"]=v/v.sum(axis=1,keepdims=True)
    if "blend" in need:
        choices["blend"]=(choices["field"]+choices["recent_pairs"])/2
    return {k:choices[k] for k in NAMES if k in need}

def evaluate(rows,p):
    idx=np.array([INDEX[labels(r)] for r in rows]); i=np.arange(len(idx))
    assert p.shape==(len(rows),120) and np.all(np.isfinite(p)) and np.allclose(p.sum(axis=1),1)
    top=np.argsort(-p,axis=1,kind="stable")[:,:13]
    hit=(top==idx[:,None]).any(axis=1)
    neg=-np.log(p[i,idx].clip(1e-15))
    payout=np.array([r["payout"] for r in rows])*hit
    return hit,neg,payout

def summary(score,mask):
    hit,neg,payout=(x[mask] for x in score); n=len(hit)
    if not n:return {}
    removed=int(payout.max())
    return dict(n=n,hit13=int(hit.sum()),hit_pct=float(hit.mean()*100),log_loss=float(neg.mean()),
                paid=int(payout.sum()),virtual_roi=float(payout.sum()/(13*n*100)*100),
                roi_without_biggest=float((payout.sum()-removed)/(13*(n-1)*100)*100) if n>1 else None)

def report(rs,out):
    groups={t:np.array([r["grade"]==t or r["tag"]==t or r["phase"]==t for r in rs])
            for t in ("SG","PG1","G1","G2","GP_MAIN","GP_SERIES","QC_MAIN","preliminary","semifinal","final")}
    groups["all"]=np.ones(len(rs),bool)
    return {k:{g:summary(v,m) for g,m in groups.items() if m.any()} for k,v in out.items()}

def blocks(rows,a,b):
    # Paired bootstrap of calendar weeks: applies identical resampling to both models.
    weeks=np.array([(np.datetime64(r["day"])-np.datetime64("1970-01-05")).astype(int)//7 for r in rows])
    unique=np.unique(weeks)
    z=np.array([[np.sum(weeks==w),np.sum((a.astype(int)-b)[weeks==w])] for w in unique])
    rng=np.random.default_rng(13)
    resamp=z[rng.integers(len(z),size=(4000,len(z)))].sum(axis=1)
    return np.quantile(100*resamp[:,1]/resamp[:,0],[.025,.975]).tolist()

def load_rows(f,m):
    metadata=json.loads(Path(m).read_text())
    rows=[];seen=set()
    for line in Path(f).open():
        r=json.loads(line);k=f'{r["day"]}/{r["jcd"]}/{r["rno"]}'
        if k in seen or r["finish"]!=metadata[k]["result"]: raise ValueError(k)
        if r["grade"] not in {"SG","PG1","G1","G2"}:raise ValueError(k)
        if len(set(labels(r)))!=3 or labels(r) not in INDEX:raise ValueError(k)
        seen.add(k)
        r["payout"]=int(metadata[k]["tri_pay"])
        rows.append(r)
    return sorted(rows,key=lambda r:(r["day"],r["jcd"],r["rno"]))

def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("features");q.add_argument("metadata");q.add_argument("output")
    args=q.parse_args()
    rows=load_rows(args.features,args.metadata); develop=[];folds={}
    for year in BUILD:
        tr=[r for r in rows if r["day"][:4]<year];te=[r for r in rows if r["day"][:4]==year]
        a={k:evaluate(te,p) for k,p in models(tr,te).items()}
        folds[year]=report(te,a)
        print(year,len(tr),len(te),{k:v["all"]["hit13"] for k,v in folds[year].items()},flush=True)
        develop.append((te,a))
    ranks={k:(sum(a[k][0].sum() for _,a in develop),-sum(a[k][1].sum() for _,a in develop)) for k in NAMES}
    chosen=max(NAMES,key=ranks.get)
    print("frozen",chosen,flush=True)
    tr=[r for r in rows if r["day"][:4]<FINAL]; te=[r for r in rows if r["day"][:4]==FINAL]
    a={k:evaluate(te,p) for k,p in models(tr,te,only={chosen,"previous","structure"}).items()}
    ci=blocks(te,a[chosen][0],a["previous"][0])
    folds[FINAL]=report(te,a)
    print(FINAL,len(tr),len(te),{k:v["all"]["hit13"] for k,v in folds[FINAL].items()},"delta95",ci,flush=True)
    Path(args.output).write_text(json.dumps(dict(training_coverage=dict(Counter(r["day"][:4] for r in rows)),
        training_first=rows[0]["day"],last=rows[-1]["day"],selected=chosen,delta_hit_pct_95=ci,
        development={k:[int(v[0]),float(-v[1])] for k,v in ranks.items()},folds=folds),
        ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__": main()
