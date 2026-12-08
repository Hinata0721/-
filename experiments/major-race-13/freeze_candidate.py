#!/usr/bin/env python3
"""Export the blend as portable JSON coefficients; validate round-trip inference offline."""
import argparse
import json
from pathlib import Path
import numpy as np
from replay import TRI, feature_rows, fit_rank, load_rows, pair_calibrate, probabilities

def rank_predict(params, rows):
    columns={s:i for i,s in enumerate(params["columns"])}
    coef=np.asarray(params["coef"])
    off=np.asarray(params["intercept"])
    out=np.zeros((3,len(rows),6))
    for ri,row in enumerate(rows):
        for li,f in enumerate(feature_rows(row,params["depth"])):
            active=[(columns[k],v) for k,v in f.items() if k in columns]
            score=off.copy()
            if active:
                ids,value=zip(*active)
                score+=coef[:,ids]@value
            out[:,ri,li]=score
    return probabilities(out)

def predict(model,rows):
    if model["schema"]!=1: raise ValueError("unknown artifact schema")
    if any(x["day"]<=model["trained_through"] for x in rows):
        raise ValueError("target must be later than final training date")
    field=rank_predict(model["field"],rows)
    recent=rank_predict(model["recent"],rows)
    tilt=np.array([model["venue_tilt"].get(str(r["jcd"]),model["global_tilt"]) for r in rows])
    recent*=np.sqrt(tilt)
    recent/=recent.sum(axis=1,keepdims=True)
    return (field+recent)/2

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("features");p.add_argument("metadata");p.add_argument("cutoff");p.add_argument("artifact")
    a=p.parse_args()
    allrows=load_rows(a.features,a.metadata)
    tr=[r for r in allrows if r["day"]<a.cutoff]
    te=[r for r in allrows if r["day"]>=a.cutoff][:48]
    if not tr or not te:raise ValueError("need training and disjoint round-trip rows")
    field={};recent={}
    x=fit_rank(tr,te,4,.28,1.,field)
    r=fit_rank(tr,tr+te,4,.75,.64,recent)
    glob,effects=pair_calibrate(tr,r)
    model=dict(schema=1,trained_through=tr[-1]["day"],n=len(tr),field=field,recent=recent,
        venue_tilt={str(k):v.tolist() for k,v in effects.items()},global_tilt=glob.tolist())
    encoded=json.dumps(model,separators=(",",":"))+"\n"
    copy=json.loads(encoded)
    y=r[len(tr):]*np.sqrt(np.array([effects.get(t["jcd"],glob) for t in te]))
    y/=y.sum(axis=1,keepdims=True)
    exact=(x+y)/2
    revived=predict(copy,te)
    np.testing.assert_allclose(revived,exact,rtol=1e-10,atol=1e-12)
    np.testing.assert_array_equal(np.argsort(-revived,kind="stable",axis=1)[:,:13],
                                  np.argsort(-exact,kind="stable",axis=1)[:,:13])
    assert len(TRI)==120
    Path(a.artifact).write_text(encoded)
    print(f'Round-trip: {len(te)} races; 120 normalized probabilities and same top 13.')

if __name__=="__main__":
    main()
