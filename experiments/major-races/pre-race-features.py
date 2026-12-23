#!/usr/bin/env python3
"""Offline pre-race features for big races; past K outcomes are updated by date."""
import argparse
from collections import Counter, defaultdict, deque
from datetime import date
import json
from pathlib import Path
import re
import unicodedata
from importlib.machinery import SourceFileLoader
archive=SourceFileLoader("saved_k",str(Path(__file__).with_name("extract-k.py"))).load_module()

B_ROW=re.compile(r"^([1-6]) (\d{4})(.{4})(\d{2})(.{2})(\d{2})([AB][12])(.*)$")
B_RACE=re.compile(r"^\s*(\d{1,2})R\s+(.*?)\s+H(\d+)m\s+電話投票締切予定(\d+:\d+)")
WIDTHS=(5,6,5,6,3,6,3,6)
K_ROW=re.compile(r"^(?:0[1-6]|[FLKSL]\d?|\S\S)\s+([1-6])\s+(\d{4})\s+")
def n(x):
    try:return float(x)
    except (ValueError,TypeError):return None
def norm(s):return unicodedata.normalize("NFKC",s)
def dayof(p):
    s=p.stem[1:7]
    return f"20{s[:2]}-{s[2:4]}-{s[4:6]}"
def b_rows(path, wants):
    out=defaultdict(dict)
    j=r=None
    for line in archive.read_archive(path).splitlines():
        m=re.fullmatch(r"(\d{2})B(BGN|END)",line.strip())
        if m:
            j=int(m[1]) if m[2]=="BGN" else None;r=None;continue
        if j is None:continue
        m=B_RACE.match(norm(line))
        if m:r=int(m[1]);continue
        if (j,r) not in wants:continue
        m=B_ROW.match(line)
        if not m:continue
        off=0;values=[]
        for w in WIDTHS:values.append(n(m[8][off:off+w]));off+=w
        lane=int(m[1])
        if lane in out[(j,r)]:
            out[(j,r)][lane]=None;continue
        out[(j,r)][lane]=dict(lane=lane,toban=int(m[2]),age=int(m[4]),weight=int(m[6]),cl=m[7],
            nat_win=values[0],nat_2=values[1],local_win=values[2],local_2=values[3],motor=int(values[4] or 0),
            motor_2=values[5],boat_2=values[7])
    return out
def k_boats(path):
    j=r=None
    for line in archive.read_archive(path).splitlines():
        m=re.fullmatch(r"(\d{2})K(BGN|END)",line.strip())
        if m:
            j=int(m[1]) if m[2]=="BGN" else None;r=None;continue
        if j is None:continue
        m=archive.HEADER.match(line)
        if m:r=int(m[1]);continue
        if r is None:continue
        t=line.strip()
        if not K_ROW.match(t):continue
        z=re.split(r" +",t)
        if len(z)<9:continue
        finish=int(z[0]) if z[0] in {"01","02","03","04","05","06"} else None
        actual_st=n(z[8]); actual_st=actual_st if actual_st is not None and 0<=actual_st<=.99 else None
        yield j,r,int(z[1]),int(z[2]),int(n(z[4]) or 0),finish,actual_st,n(z[6])

def mean(xs,default=0.):
    return sum(xs)/len(xs) if xs else default
def features(b, old, near, engine, meet, trial, ex):
    old_ok=[t for t in old if t[1] is not None]
    near_ok=[t for t in near if t[1] is not None]
    past_st=[t[2] for t in old_ok if t[2] is not None][-20:]
    strength=lambda t:6-t[1]
    A={"natw":(b["nat_win"] or 0)/10,"nat2":(b["nat_2"] or 0)/100,"localw":(b["local_win"] or 0)/10,"local2":(b["local_2"] or 0)/100,
       "no_local":int(not b["local_win"]),"class="+b["cl"]:1,"age":b["age"]/60,"weight":b["weight"]/60}
    M={"motor2":(b["motor_2"] or 0)/100,"boat2":(b["boat_2"] or 0)/100,"no_motor":int(not b["motor_2"])}
    R={"player_n":len(old_ok)/50,"recent_win":(sum(t[1]==1 for t in old_ok)+2)/(len(old_ok)+12),
       "recent_top3":(sum(t[1]<=3 for t in old_ok)+6)/(len(old_ok)+12),
       "past_st":mean(past_st,.17),"venue_n":min(50,len(near_ok))/50,
       "venue_form":(sum(strength(t) for t in near_ok)+25)/(len(near_ok)+10)/5,
       "motor_recent":(sum(x for x in engine)+25)/(len(engine)+10)/5 if b["motor_2"] else .5,
       "meet_form":(sum(meet)+10)/(len(meet)+4)/5,"meet_n":min(8,len(meet))/8}
    Q={"trial_position_proxy":(sum(trial)+5)/(len(trial)+2)/5,"trial_n":len(trial)/3}
    X={"ex_hist":(ex-6.7) if ex is not None and 6<ex<8 else 0,
       "no_ex_hist":int(ex is None or not 6<ex<8)}
    return [A,M,R,Q,X]

def main():
    cli=argparse.ArgumentParser();cli.add_argument("k_dir");cli.add_argument("b_dir");cli.add_argument("selected");cli.add_argument("output")
    a=cli.parse_args()
    selected=defaultdict(dict)
    for k,r in json.loads(Path(a.selected).read_text()).items():selected[r["day"]][(r["jcd"],r["rno"])]=r
    player=defaultdict(lambda:deque(maxlen=50));local=defaultdict(lambda:deque(maxlen=40));motor=defaultdict(lambda:deque(maxlen=25))
    meetings=defaultdict(lambda:deque(maxlen=20));trials=defaultdict(lambda:deque(maxlen=6))
    stats=Counter(total=sum(map(len,selected.values())))
    for k_file in sorted(Path(a.k_dir).glob("k*.lzh")):
        day=dayof(k_file); ordinal=date.fromisoformat(day).toordinal()
        boats=list(k_boats(k_file)); wants=selected.get(day,{})
        if wants:
            b=Path(a.b_dir)/("b"+k_file.stem[1:]+".lzh")
            br=b_rows(b,wants) if b.exists() else {}
            measured={ (j,r,l):(who,ex) for j,r,l,who,_,_,_,ex in boats if (j,r) in wants }
            for (j,r),race in wants.items():
                source=br.get((j,r),{})
                if set(source)!=set(range(1,7)) or not all(source.values()):
                    stats["missing_public_lineup"]+=1;continue
                b6=[source[i] for i in range(1,7)]
                if len({q["toban"] for q in b6})!=6 or any(measured.get((j,r,l),(None,))[0]!=q["toban"] for l,q in enumerate(b6,1)):
                    stats["lineup_disagreement"]+=1;continue
                out=[]
                for q in b6:
                    who=q["toban"]; ex=measured[(j,r,q["lane"])][1]
                    mh=[v for d,v in motor[(j,q["motor"])] if 0<ordinal-d<=55]
                    form=[v for d,v in meetings[(j,race["meeting"],who)] if 0<ordinal-d<=12]
                    prior=[v for d,v in trials[(j,race["meeting"],race["phase"],who)] if 0<ordinal-d<=6]
                    packs=features(q,player[who],local[(j,who)],mh,form,prior,ex)
                    out.append({"lane":q["lane"],"f":packs})
                print(json.dumps({"day":day,"grade":race["grade"],"tag":race["tag"],"phase":race["phase"],"jcd":j,"rno":r,
                  "finish":race["result"],"ex_weather":[race["wind"],race["wave"]],"b":out},separators=(",",":")),file=fd)
                stats["complete"]+=1
        # Strict barrier: all features for this day emitted before any of its outcomes are recorded.
        for j,r,l,who,engine,finish,st,_ in boats:
            if finish is None:continue
            player[who].append((ordinal,finish,st));local[(j,who)].append((ordinal,finish,st))
            if engine:motor[(j,engine)].append((ordinal,6-finish))
            meta=wants.get((j,r))
            if meta:
                meetings[(j,meta["meeting"],who)].append((ordinal,6-finish))
                if meta["phase"] in ("trial1","trial2","trial"):
                    trials[(j,meta["meeting"],meta["phase"],who)].append((ordinal,6-finish))
    print(json.dumps(stats))
if __name__=="__main__":
    import sys
    # -- output is opened within a small wrapper; features.py has no network access.
    if len(sys.argv)!=5:
        sys.exit("Usage: pre-race-features.py K_DIR B_DIR selected.json output.jsonl")
    with open(sys.argv[4],"w",encoding="utf-8") as fd: main()
