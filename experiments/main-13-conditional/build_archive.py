#!/usr/bin/env python3
"""Read a checked-out archive only; audit day, race and six-boat B/K matches."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import re
import sys
from importlib.machinery import SourceFileLoader

def init(experiment_dir):
    global kmod, bmod, raw
    base=Path(experiment_dir)
    kmod=SourceFileLoader("result_parser",str(base/"extract-k.py")).load_module()
    bmod=SourceFileLoader("program_parser",str(base/"pre-race-features.py")).load_module()
    bmod.archive.read_archive=kmod.read_archive=lru_cache(maxsize=3)(kmod.read_archive)

def dayof(p):
    s=p.stem[1:]; return f'20{s[:2]}-{s[2:4]}-{s[4:]}'

def run(pair):
    k,b=pair; d=dayof(k)
    try:
        rs=kmod.parse_text(kmod.read_archive(k),d)
        keys={(r["jcd"],r["rno"]) for r in rs}
        if len(keys)!=len(rs): raise ValueError("duplicate result key")
        fields=bmod.b_rows(b,keys) if b and keys else {}
        boats={}
        for j,r,l,who,*rest in bmod.k_boats(k):
            if (j,r) in keys:
                boats[(j,r,l)]=who
        counts=Counter()
        used=[]
        for r in rs:
            j,rno=r["jcd"],r["rno"]
            f=fields.get((j,rno),{})
            if len(f)!=6 or not all(f.values()):
                counts["missing_lineup"]+=1; continue
            if len({v["toban"] for v in f.values()})!=6 or any(boats.get((j,rno,l))!=v["toban"] for l,v in f.items()):
                counts["different_lineup"]+=1; continue
            nat=[f[i]["nat_win"] for i in range(1,7)]
            if not all(x is not None and 0<x<=10 for x in nat):
                counts["missing_form"]+=1; continue
            nearest=max(range(1,6),key=lambda i:nat[i])
            gap=nat[0]-nat[nearest]
            context=("strong" if gap>=.5 else "weak" if gap<=-.5 else "close")+(":in" if nearest<=2 else ":out")
            used.append({k:r[k] for k in ["day","jcd","rno","result","tri_pay"]}|{"context":context})
        return d,len(rs),dict(counts),used,None
    except (RuntimeError,ValueError,OSError) as e:
        return d,0,{},[],str(e)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw");p.add_argument("parser_dir");p.add_argument("output")
    a=p.parse_args();raw=Path(a.raw)
    kb={dayof(p):p for p in (raw/"K").glob("k*.lzh") if re.fullmatch(r"k\d{6}",p.stem)}
    bb={dayof(p):p for p in (raw/"B").glob("b*.lzh") if re.fullmatch(r"b\d{6}",p.stem)}
    acc={};errors={}; rows=[]
    for day in sorted(kb.keys()|bb.keys()):
        s=acc.setdefault(day[:4],Counter())
        s["K_days"]+=day in kb;s["B_days"]+=day in bb
    pairs=[(kb[d],bb.get(d)) for d in sorted(kb)]
    with ProcessPoolExecutor(max_workers=4,initializer=init,initargs=(a.parser_dir,)) as pool:
        for d,n,c,rs,e in pool.map(run,pairs,chunksize=8):
            if e:errors[d]=e
            s=acc[d[:4]];s["results"]+=n;s["joined"]+=len(rs);s.update(c);rows.extend(rs)
    Path(a.output).write_text(json.dumps(dict(races=rows,coverage=acc,errors=errors),separators=(",",":")))
    print(json.dumps(dict(coverage=acc,errors=errors),ensure_ascii=False),flush=True)
if __name__=="__main__":
    main()
