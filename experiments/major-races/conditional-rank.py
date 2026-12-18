#!/usr/bin/env python3
"""Year-forward comparisons with rank-conditional probabilities, no external data."""
import argparse
from itertools import permutations
import json
import os
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

COMBOS=np.array(list(permutations(range(6),3)),dtype=int)
CI={tuple(a):i for i,a in enumerate(COMBOS)}
VARIANTS={"structure":0,"program":1,"equipment":2,"past_form":3,"trial_proxy":4,"historical_ex_weather":5}
def number(z):
    v=float(z)
    return v if np.isfinite(v) else 0.0
def design(r,depth):
    rows=[]
    for b in r["b"]:
        l=b["lane"];g=r["grade"];s=r["phase"];v=r["jcd"];tag=r["tag"]
        one={"lane="+str(l):1,"venue-lane=%s/%s"%(v,l):1,"grade-lane=%s/%s"%(g,l):1,
             "stage-lane=%s/%s"%(s,l):1,"grade-stage-lane=%s/%s/%s"%(g,s,l):1,
             "special-lane=%s/%s/%s"%(tag,s,l):1}
        for pack in b["f"][:depth]:
            one.update({k:number(x) for k,x in pack.items()})
        if depth>=5:
            one["wind_hist*lane"+str(l)]=r["ex_weather"][0]/6
            one["wave_hist*lane"+str(l)]=r["ex_weather"][1]/6
        rows.append(one)
    if depth:
        # Boat-level advantages are calculated within the visible field, not against future races.
        for k in ("natw","localw","motor2","boat2","recent_win","past_st","meet_form","trial_position_proxy","ex_hist"):
            if k not in rows[0]:continue
            m=sum(row[k] for row in rows)/6
            for row in rows:row[k+"_rel"]=row[k]-m
    return rows
def labels(r):return np.array([int(z)-1 for z in r["finish"].split("-")],dtype=int)
def flat(rs,depth):return [d for r in rs for d in design(r,depth)]
def train_predict(train,test,depth):
    vec=DictVectorizer()
    x=vec.fit_transform(flat(train,depth));z=vec.transform(flat(test,depth))
    y=np.stack([labels(r) for r in train])
    keep=np.ones((len(train),6),dtype=bool)
    fitted=[]
    for rank in range(3):
        lab=np.zeros_like(keep,dtype=int); lab[np.arange(len(train)),y[:,rank]]=1
        m=LogisticRegression(max_iter=220,C=1.0,solver="lbfgs",tol=.0003)
        m.fit(x[keep.ravel()],lab.ravel()[keep.ravel()])
        pred=np.asarray(m.decision_function(z)).reshape(len(test),6)
        w=np.exp(pred-pred.max(axis=1,keepdims=True))
        fitted.append(w/w.sum(axis=1,keepdims=True))
        keep[np.arange(len(train)),y[:,rank]]=False
    return fitted
def triples(scores):
    p,q,z=[np.maximum(np.asarray(s,dtype=float),1e-12) for s in scores]
    p=p/p.sum();q=q/q.sum();z=z/z.sum()
    a,b,c=COMBOS.T
    w=p[a]*q[b]/(1-q[a])*z[c]/(1-z[a]-z[b])
    return w/w.sum()
def eval_rows(test,scores):
    out={}
    for i,r in enumerate(test):
        k=labels(r);idx=CI[tuple(k)]
        w=triples([s[i] for s in scores])
        rank=1+int(np.sum((w>w[idx])|((w==w[idx])&(np.arange(len(w))<idx))))
        keys={"ALL",r["grade"],r["grade"]+"/"+r["phase"],r["tag"],r["tag"]+"/"+r["phase"]}
        for key in keys:
            a=out.setdefault(key,[0,0,0,0.])
            a[0]+=1;a[1]+=rank<=13;a[2]+=np.argmax(scores[0][i])==k[0];a[3]-=np.log(max(w[idx],1e-15))
    return out
def merge_stats(a,b):
    for k,x in b.items():
        if k not in a:a[k]=[0,0,0,0.]
        for i,v in enumerate(x):a[k][i]+=v
def render(data):return {k:{"n":int(x[0]),"hit13":int(x[1]),"winner":int(x[2]),"logLoss":float(x[3]/x[0])} for k,x in data.items()}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("features_jsonl");ap.add_argument("output");args=ap.parse_args()
    rr=[json.loads(x) for x in Path(args.features_jsonl).read_text().splitlines() if x]
    summaries={k:{} for k in VARIANTS};folds=[]
    for year in (2024,2025,2026):
        train=[r for r in rr if r["day"]<f"{year}-01-01"]
        test=[r for r in rr if r["day"].startswith(str(year))]
        if not train or not test:continue
        fold={"year":year,"train_n":len(train),"test_n":len(test),"variants":{}}
        for k,d in VARIANTS.items():
            metrics=eval_rows(test,train_predict(train,test,d))
            fold["variants"][k]=render(metrics)
            merge_stats(summaries[k],metrics)
        folds.append(fold)
        print(year,len(train),len(test),{k:v["ALL"]["hit13"] for k,v in fold["variants"].items()},flush=True)
    Path(args.output).write_text(json.dumps({"input":len(rr),"all":{k:render(v) for k,v in summaries.items()},"years":folds},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
