"""Join six-lane saved program inputs to independently audited historical race keys."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from importlib.machinery import SourceFileLoader
import numpy as np
COLS=('nat_win','nat_2','local_win','local_2','motor_2','boat_2','age','weight')
def init(parser):
    global read
    read=SourceFileLoader('program',str(Path(parser)/'pre-race-features.py')).load_module().b_rows
def day(work):
    p,rows=work
    vals=read(p,{(int(r['jcd']),int(r['rno'])) for r in rows})
    features=[];meta=[]
    for r in rows:
        x=vals.get((r['jcd'],r['rno']),{})
        if len(x)!=6 or not all(x.values()): continue
        if len({v['toban'] for v in x.values()})!=6:continue
        col=[]
        for i in range(1,7):
            b=x[i]; col.append([b[z] if b[z] is not None else 0 for z in COLS]+[{'A1':1.,'A2':.67,'B1':.33,'B2':0.}.get(b['cl'],0.)])
        features.append(col)
        meta.append([int(r['day'].replace('-','')),r['jcd'],r['rno'],*(int(t)-1 for t in r['result'].split('-')),r['tri_pay']])
    return np.asarray(features,np.float32).reshape(-1,6,9),np.asarray(meta,np.int32).reshape(-1,7)
def main():
    p=argparse.ArgumentParser();p.add_argument('b');p.add_argument('archive');p.add_argument('parser');p.add_argument('latest');p.add_argument('out');a=p.parse_args()
    m=defaultdict(list)
    for r in json.loads(Path(a.archive).read_text())['races']:m[r['day']].append(r)
    if a.latest!='-':
        for k,v in json.loads(Path(a.latest).read_text()).items():
            j,n=map(int,k.split('-'))
            if isinstance(v.get('tri'),str) and v.get('tri_pay',0)>0:
                m['2026-12-08'].append(dict(day='2026-12-08',jcd=j,rno=n,result=v['tri'],tri_pay=v['tri_pay']))
    work=[(Path(a.b)/('b'+d.replace('-','')[2:]+'.lzh'),rr) for d,rr in sorted(m.items())]
    with ProcessPoolExecutor(max_workers=4,initializer=init,initargs=(a.parser,)) as pool:
        out=list(pool.map(day,work,chunksize=8))
    X=np.concatenate([x for x,_ in out]);Y=np.concatenate([y for _,y in out])
    if len(Y)!=len(set(map(tuple,Y[:,:3]))):raise ValueError('duplicate keys')
    np.savez(a.out,x=X,y=Y)
    print('six-lane rows',len(Y),flush=True)
if __name__=='__main__':main()
