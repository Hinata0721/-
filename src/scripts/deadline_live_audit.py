"""Read-only audit of version 2.1 picks logged before the deadline."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deadline_policy_study import COMBOS, KEY, pack

JST = timezone(timedelta(hours=9))
TICKETS = set(COMBOS)


def lead_seconds(log):
    try:
        stamp = datetime.fromisoformat(log["at"])
        if stamp.utcoffset() is None:
            return None
        stamp = stamp.astimezone(JST)
        close = datetime.strptime(log["day"]+" "+log["deadline"],"%Y-%m-%d %H:%M").replace(tzinfo=JST)
        if close.date()!=stamp.date():
            return None
        return (close-stamp).total_seconds()
    except (KeyError,TypeError,ValueError):
        return None


def last_log(lines, start, end, minimum):
    records = {}
    for raw in lines:
        s = json.loads(raw)
        day = s.get("day","")
        if s.get("version")!="2.1" or s.get("engine")!="mix" or not start<=day<=end:
            continue
        lead=lead_seconds(s)
        if lead is None or lead<=0 or lead<minimum:
            continue
        stamp = datetime.fromisoformat(s["at"])
        key = (day,s["jcd"],s["rno"])
        if key not in records or stamp>records[key][0]:
            records[key]=(stamp,s)
    return {k:s for k,(_,s) in records.items()}


def eligible(s):
    e=s.get("evidence") or {}
    w=(s.get("wx") or {}).get("wind")
    c=s.get("combos") or []
    return bool(e.get("complete") and isinstance(w,(int,float)) and 0<=w<=4
                and len(c)==13 and len(set(c))==13 and set(c)<=TICKETS)


def miss_stage(combo, picks, shadow):
    if combo in picks:
        return "hit"
    if combo in shadow[13:] and len(shadow)==18 and shadow[:13]==picks:
        return "rank_14_to_18"
    if not any(c[0]==combo[0] for c in picks):
        return "winner_absent"
    if not any(c[:3]==combo[:3] for c in picks):
        return "first_two_absent"
    return "other_third_or_unknown"


def evaluate(records, results, days):
    d = dict(candidates=len(records),predeadline_eligible=0,eligible_bet=0,unsettled_bet=0,
             invalid_stakes=0,stages={},stats_by_day={})
    counts = Counter()
    agg = []
    for key,s in sorted(records.items()):
        if not eligible(s):
            continue
        d["predeadline_eligible"]+=1
        if s.get("state")!="bet":
            continue
        d["eligible_bet"]+=1
        if key not in results.index:
            d["unsettled_bet"]+=1
            continue
        row=results.loc[key]
        picks, units=s["combos"],s.get("stakes") or []
        if len(units)!=13 or any(not isinstance(x,(int,float)) or x<100 or x%100 for x in units):
            d["invalid_stakes"]+=1
            continue
        combo=row["tri"]
        correct=combo in picks
        pay=(units[picks.index(combo)]/100*row["tri_pay"]) if correct else 0.
        counts[miss_stage(combo,picks,(s.get("shadow") or {}).get("combos18") or [])]+=1
        agg.append((key[0],correct,sum(units),pay))
    for day in sorted({a[0] for a in agg}):
        part=[a for a in agg if a[0]==day]
        d["stats_by_day"][day]=pack(len(part),sum(a[1] for a in part),sum(a[2] for a in part),
                                    sum(a[3] for a in part),1)
    d["stages"]=dict(counts)
    d["stats"]=pack(len(agg),sum(a[1] for a in agg),sum(a[2] for a in agg),sum(a[3] for a in agg),days)
    return d


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log",type=Path,default=Path("work/live_log.jsonl"))
    ap.add_argument("--results",type=Path,required=True)
    ap.add_argument("--start",default="2026-12-04")
    ap.add_argument("--end",default="2026-12-05")
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    days=(pd.Timestamp(a.end)-pd.Timestamp(a.start)).days+1
    if days<1:
        ap.error("Invalid date interval")
    r=pd.read_csv(a.results,usecols=KEY+["tri","tri_pay"])
    r=r.loc[r.tri.isin(TICKETS)&r.tri_pay.gt(0)].set_index(KEY,verify_integrity=True)
    lines=a.log.read_text().splitlines()
    rows={str(s):evaluate(last_log(lines,a.start,a.end,s),r,days) for s in (0,60,300)}
    with a.output.open("x") as f:
        json.dump(dict(start=a.start,end=a.end,minimum_seconds=rows,version="2.1"),f,indent=2)
    print({k:(v["predeadline_eligible"],v["stats"],v["stages"]) for k,v in rows.items()},flush=True)


if __name__=="__main__":
    main()
