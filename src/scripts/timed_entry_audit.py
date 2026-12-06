"""Compare saved, timestamped exhibition entry with actual entry from local results."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deadline_policy_study import KEY
from entry_propensity_study import COURSES, load_history

IDENTITY = list(range(1,7))


def minute(value):
    try:
        h,m=map(int,value.split(":"))
    except (TypeError,ValueError,AttributeError):
        return None
    return h*60+m if 0<=h<=23 and 0<=m<=59 else None


def saved_entry(files,start,end,lead):
    out={}
    for f in files:
        with gzip.open(f,"rt") as inp:
            for line in inp:
                row=json.loads(line)
                day=row.get("day","")
                at,close=map(minute,(row.get("at"),row.get("deadline")))
                if not (start<=day<=end) or None in (at,close) or not lead<=close-at<=30:
                    continue
                b=row.get("beforeinfo") or {}
                wind=(b.get("weather") or {}).get("wind")
                s=b.get("st") or {}
                order=[(s.get(str(i)) or {}).get("course") for i in IDENTITY]
                if set(order)!=set(IDENTITY) or not isinstance(wind,(int,float)) or not 0<=wind<=4:
                    continue
                key=(pd.Timestamp(day),int(row["jcd"]),int(row["rno"]))
                if key not in out or at>=out[key][0]:
                    out[key]=(at,order)
    return {k:v[1] for k,v in out.items()}


def evaluate(observed,target):
    result=dict(matched=0,actual_changed=0,exhibition_changed=0,both_changed=0,exact_match=0,
                exact_when_actual_change=0,predicted_inside_boat_correct=0,program_inside_boat_correct=0)
    for k,ex in observed.items():
        if k not in target.index:
            continue
        actual=list(COURSES[int(target.loc[k])]+1)
        a,e=(g!=IDENTITY for g in (actual,ex))
        result["matched"]+=1
        result["actual_changed"]+=int(a)
        result["exhibition_changed"]+=int(e)
        result["both_changed"]+=int(a and e)
        result["exact_match"]+=int(actual==ex)
        result["exact_when_actual_change"]+=int(a and actual==ex)
        result["predicted_inside_boat_correct"]+=int(actual.index(1)==ex.index(1))
        result["program_inside_boat_correct"]+=int(actual[0]==1)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshots",type=Path,default=Path("snapshots"))
    ap.add_argument("--history",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--start",default="2026-12-02")
    ap.add_argument("--end",default="2026-12-05")
    args=ap.parse_args()
    _,labels=load_history(args.history)
    target=labels.set_index(KEY,verify_integrity=True).entry_target
    filenames=list(sorted(args.snapshots.glob("*/*/*.jsonl.gz")))
    results={}
    for lead in (5,10,15):
        entries=saved_entry(filenames,args.start,args.end,lead)
        results[str(lead)]=dict(complete_observed=len(entries),**evaluate(entries,target))
    with args.output.open("x") as f:
        json.dump(dict(start=args.start,end=args.end,lead_minutes=results),f,indent=2)
    print(results,flush=True)


if __name__=="__main__":
    main()
