"""Same-race frozen comparison; no downloads, recommendations, or production changes."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from model import LOOK,predict,grouped

def true_index(r): return LOOK[tuple(r)]

def report(h,pays):
    pays=np.asarray(pays,dtype=np.int64)
    n=len(pays)
    if not n:return None
    best=np.where(np.any(np.array(list(h.values())),axis=0),pays,0)
    deleted=int(best.argmax()) if best.max()>0 else None
    return {k:dict(n=n,hit=int(s.sum()),hit_pct=100*float(s.mean()),
                   roi=100*float(np.dot(s,pays))/(n*1300),
                   roi_without_shared_top=None if n<2 or deleted is None else float(
                     100*(np.dot(s,pays)-s[deleted]*pays[deleted])/((n-1)*1300)))
            for k,s in h.items()}

def top(p):return np.argsort(-p,axis=1,kind='stable')[:,:13]
def evaluate(x,y,w,records,cutoff=20260101):
    archive=(y[:,0]>=cutoff)&(y[:,0]<=20261207)
    yp=y[archive]; ix=np.array([true_index(r) for r in yp[:,3:6]])
    ht=[]
    indices=np.flatnonzero(archive)
    for start in range(0,len(indices),1000):
        i=indices[start:start+1000];q=predict(x[i],y[i],w);ht.append(top(q))
    matches=(np.concatenate(ht)==ix[:,None]).any(axis=1) if ht else np.empty(0,dtype=bool)
    ratings={tuple(row[:3]):i for i,row in enumerate(y)}
    found=[]
    for r in records:
        j,n=map(int,r['key'].split('-'));d=int(r['day'].replace('-',''))
        i=ratings.get((d,j,n))
        if i is None or d<cutoff:continue
        tri,amt=y[i,3:6],y[i,6]
        if r['result']!='-'.join(str(t+1) for t in tri) or r['tri_pay']!=amt:continue
        found.append((i,r))
    if not found:raise ValueError('no strict matches')
    ix2=np.array([i for i,r in found]);a=y[ix2]; outs=np.array([true_index(r) for r in a[:,3:6]])
    pay=a[:,6];h={}
    p=predict(x[ix2],a,w)
    odds=np.array([r['odds'] for _,r in found]);market=1/odds;market/=market.sum(axis=1,keepdims=True)
    for name,q in [('B_only',p),('market',market),('B_market50',np.sqrt(p*market)),
                   ('B_market75',p**.25*market**.75)]:
        h[name]=(top(q)==outs[:,None]).any(axis=1)
    h['production']=np.array([r['result'] in r['site'] for _,r in found])
    print('historical',int(matches.sum()),len(matches),'strict',len(found),flush=True)
    cut=np.array([r['cut'] for _,r in found])
    # December 8 at 18:03:27 JST: previous inspection cursor; later slice is very small.
    from datetime import datetime
    past=int(datetime.fromisoformat('2026-12-08T18:03:27+09:00').timestamp()*1000)
    dates=np.array([r['day'] for _,r in found]);s=np.array([r['state']=='bet' for _,r in found])
    def stat(keep):
        return {tag:report({k:b[q] for k,b in h.items()},pay[q]) for tag,q in [
                ('all',keep),('recommended',keep&s),('skip',keep&~s)]}
    return dict(historical=report({'B_only':matches},yp[:,6]),strict_seen=stat(cut<=past),
                strict_later=stat(cut>past),strict_daily={d:stat(dates==d) for d in sorted(set(dates))},
                coverage={'strict_available':len(records),'matched':len(found)},
                archive_by_year={str(k):int((y[:,0]//10000==k).sum()) for k in range(2022,2027)})

def main():
    a=argparse.ArgumentParser();a.add_argument('matrix');a.add_argument('weights');a.add_argument('strict');a.add_argument('out');z=a.parse_args()
    m=np.load(z.matrix);f=json.loads(Path(z.weights).read_text())
    out=evaluate(m['x'],m['y'],f['weights'],json.loads(Path(z.strict).read_text()),f['trained_before'])
    Path(z.out).write_text(json.dumps(out,separators=(',',':'))+'\n')
if __name__=='__main__':main()
