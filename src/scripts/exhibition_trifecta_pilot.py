"""Small, offline December ablation: shared incumbent versus a learned exhibition correction."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

import conditional_backtest as bt
import features
import mixmodel as mx


def minute(value):
    try:
        h, m = map(int, value.split(":"))
    except (AttributeError, TypeError, ValueError):
        return None
    return 60*h+m if 0 <= h <= 23 and 0 <= m <= 59 else None


def pick_snapshots(directory, start, end, lead=5):
    """Latest complete snapshot still at least lead minutes from closing."""
    records = {}
    for filename in sorted(Path(directory).glob("*/*/*.jsonl.gz")):
        with gzip.open(filename, "rt", encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                day = s.get("day")
                if not isinstance(day, str) or not start <= day <= end:
                    continue
                at, close = minute(s.get("at")), minute(s.get("deadline"))
                if at is None or close is None or not 30 >= close-at >= lead:
                    continue
                b = s.get("beforeinfo") or {}
                st, boats, w = b.get("st") or {}, b.get("boats") or {}, b.get("weather") or {}
                lanes = [str(l) for l in range(1,7)]
                if any(l not in st or l not in boats for l in lanes):
                    continue
                courses, starts, times = ([source[l].get(field) for l in lanes]
                    for source, field in ((st,"course"), (st,"st"), (boats,"ex_time")))
                if set(courses) != set(range(1,7)):
                    continue
                values = starts + times + [w.get("wind"), w.get("wave")]
                if not all(isinstance(x,(float,int)) and np.isfinite(x) for x in values):
                    continue
                key = (day,int(s["jcd"]),int(s["rno"]))
                if key not in records or records[key][0] <= at:
                    records[key] = (at, close, courses, starts, times, w["wind"], w["wave"])
    return records


def restore_incumbent(snap, output):
    """Replay only saved pre-race data. Model files are read, never rewritten."""
    dates = sorted({k[0] for k in snap})
    kr, kb, br, bb = features.load()
    end = pd.Timestamp(dates[-1])
    kr, kb, br, bb = (d[d.date <= end] for d in (kr,kb,br,bb))
    race_rows, boat_rows = [], []
    for (d,j,r), (at, close, course, st, ex, wind, wave) in sorted(snap.items()):
        race_rows.append((pd.Timestamp(d),j,r,wind,wave,at,close))
        boat_rows.extend((pd.Timestamp(d),j,r,l+1,ex[l],course[l],st[l]) for l in range(6))
    key=bt.KEY
    lane_keys=key+["lane"]
    race_snap = pd.DataFrame(race_rows,columns=key+["observed_wind","observed_wave","at_min","close_min"])
    boat_snap = pd.DataFrame(boat_rows,columns=lane_keys+["observed_ex","display_course","display_st"])
    recent_bb = bb[bb.date.isin(pd.to_datetime(dates))]
    # The feature builder still sees the full past K history. Restrict only the
    # program rows that it has to emit, not the history it computes statistics on.
    ks = kb.merge(boat_snap[lane_keys+["observed_ex"]], on=lane_keys, how="left", validate="one_to_one")
    ks["ex_time"] = ks.pop("observed_ex").combine_first(ks.ex_time)
    rs = kr.merge(race_snap[key+["observed_wind","observed_wave"]], on=key, how="left", validate="one_to_one")
    rs["wind"] = rs.pop("observed_wind").combine_first(rs.wind)
    rs["wave"] = rs.pop("observed_wave").combine_first(rs.wave)
    if "b_race_name" in br:
        rs = rs.merge(br[key+["b_race_name"]], on=key, how="left", validate="one_to_one")
        rs["race_name"] = rs.pop("b_race_name").combine_first(rs.race_name)
    data = features.build((rs,ks,br,recent_bb))
    data = (data.merge(boat_snap.drop(columns="observed_ex"),on=lane_keys,how="inner",validate="one_to_one")
                .merge(race_snap[key+["at_min","close_min"]],on=key,validate="many_to_one"))
    data = data[data.groupby(key).lane.transform("size").eq(6)].sort_values(lane_keys)
    print(f"complete feature rows: {len(data)//6} races",flush=True)
    # Historical ratings from the production engine; state for each day reads
    # strictly earlier results, and the cache is separate from work/mix.
    model = mx.load()
    rows, probs, local_feats = [], [], []
    for when, group in data.groupby("date",sort=True):
        state=mx.rating_state(kb,bb,when,cache=str(output/f"rating_{when:%Y%m%d}.npz"))
        _, prob = mx.predict(mx.flags(mx.add_rating_feats(group,state)),model)
        rows.append(group.iloc[::6][key+["wind","tri","tri_pay"]])
        probs.append(prob)
        local_feats.append(group[["display_course","display_st"]].to_numpy().reshape(-1,6,2))
        print(f"{when.date()}: reconstructed {len(prob)} races",flush=True)
    return pd.concat(rows,ignore_index=True),np.concatenate(probs),np.concatenate(local_feats)


def correction_features(ex):
    course, st = ex[:,:,0], ex[:,:,1]
    change = (np.arange(1,7)[None,:]-course)/5.
    speed = np.clip((np.abs(st).mean(1,keepdims=True)-np.abs(st))/.10,-3,3)
    f = np.stack((change,speed,(st<0).astype(float)),axis=2)
    return f[:,bt.PERMS,:].reshape(-1,120,9)


def fit_correction(base, x, y):
    rows=np.arange(len(y))
    prior=np.log(np.clip(base,1e-9,1))
    def loss(b):
        q=softmax(prior+x@b,axis=1)
        score=-np.log(np.maximum(q[rows,y],1e-12)).mean()+.03*(b@b)
        q[rows,y]-=1
        grad=np.einsum("ij,ijk->k",q,x)/len(y)+.06*b
        return score,grad
    result=minimize(loss,np.zeros(x.shape[-1]),jac=True,method="L-BFGS-B")
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return result.x


def run_pilot(races, p, ex, minimum):
    target=pd.Categorical(races.tri,categories=bt.COMBOS).codes
    ok=(target>=0) & races.wind.between(0,4).to_numpy() & races.tri_pay.gt(0).to_numpy()
    races, p, x, target=races.loc[ok].reset_index(drop=True),p[ok],correction_features(ex[ok]),target[ok]
    days=[]
    for d in races.date.drop_duplicates():
        train=(races.date<d).to_numpy()
        test=np.flatnonzero(races.date.eq(d).to_numpy())
        if train.sum()<minimum or len(test)<18:
            continue
        b=fit_correction(p[train],x[train],target[train])
        q=softmax(np.log(np.clip(p[test],1e-9,1))+x[test]@b,axis=1)
        op,conf,sp=bt.tickets(p[test]); oq,_,sq=bt.tickets(q)
        i=np.argsort(-conf,kind="stable")[:18]
        r=races.iloc[test]
        days.append(dict(date=str(d.date()),candidates=len(test),train=int(train.sum()),
                         baseline=bt.summary(r,target[test],op,sp,i,1),
                         exhibition=bt.summary(r,target[test],oq,sq,i,1),
                         coefficients=b.tolist()))
    if not days:
        raise ValueError("No holdout day with 18 eligible candidates and enough earlier observations")
    return dict(eligible=len(races),days=days,pooled={name:bt.pack(*(sum(d[name][k] for d in days)
         for k in ("n","hits","spent","payout","days"))) for name in ("baseline","exhibition")})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshots",type=Path,default=Path("snapshots"))
    ap.add_argument("--start",default="2026-12-02")
    ap.add_argument("--end",default="2026-12-05")
    ap.add_argument("--min-lead",type=int,default=5)
    ap.add_argument("--min-train",type=int,default=50)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    if not 1<=args.min_lead<=30 or args.min_train<1:
        ap.error("Use a 1–30 minute minimum lead and positive training minimum")
    snap=pick_snapshots(args.snapshots,args.start,args.end,args.min_lead)
    if not snap:
        raise ValueError("No complete pre-deadline historical snapshots")
    args.output.mkdir(parents=True,exist_ok=False)
    print(f"{len(snap)} complete snapshots at >= {args.min_lead} min to close",flush=True)
    pd.options.mode.copy_on_write=True
    races,p,ex=restore_incumbent(snap,args.output)
    result=run_pilot(races,p,ex,args.min_train)
    result.update(start=args.start,end=args.end,min_lead=args.min_lead,full_snapshots=len(snap),reconstructed=len(races))
    (args.output/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(result["pooled"],flush=True)


if __name__=="__main__":
    main()
