import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
import pandas as pd, numpy as np, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0,ROOT + '/src/scripts')
from model import PERMS
from scrape_official import fetch, parse_odds3t
def tickets(nm):
    e=pd.read_pickle(ROOT + f'/work/extra_{nm}.pkl'); e=e[e.have]
    rows=[]
    for _,x in e.iterrows():
        o,_=parse_odds3t(fetch('odds3t',x.date.strftime('%Y%m%d'),int(x.jcd),int(x.rno)))
        cum=np.array(x.cum); p=np.diff(np.concatenate([[0],cum]))
        for rk,(ci,pp) in enumerate(zip(x.order[:20],p[:20]),1):
            c='%d-%d-%d'%tuple(PERMS[ci]+1); od=o.get(c)
            rows.append(dict(race=(x.date,x.jcd,x.rno),rank=rk,p=pp,odds=od,hit=(c==x.tri),pay=x.tri_pay if c==x.tri else 0,
                             filt=(x.axis_course==x.axis) and (x.parts_axis=="") and ((x.wind_bi or 0)<=4)))
    return pd.DataFrame(rows)
for nm in ['valid','test']:
    t=tickets(nm); t=t[t.odds.notna()&t.filt]; t['ev']=t.p*t.odds
    nr=t.race.nunique()
    print('==',nm,'races',nr)
    for lab,s in [('12点全部',t[t['rank']<=12]),('上位3点',t[t['rank']<=3]),('上位6点',t[t['rank']<=6])]+[(f'EV>={k}(上位20から)',t[t.ev>=k]) for k in [0.9,1.0,1.1,1.2,1.4]]+[(f'EV>={k}&上位12',t[(t.ev>=k)&(t['rank']<=12)]) for k in [1.0,1.2]]:
        g=s.groupby('race').agg(n=('hit','size'),h=('hit','max'),pay=('pay','sum'))
        print(f"{lab:22s} 買ったR={len(g):4d} 点/R={g.n.mean():.1f} 的中率={g.h.mean():.3f} 回収率={g.pay.sum()/(g.n.sum()*100):.3f}")
print('---- 点数別 / 確率比例')
for nm in ['valid','test']:
    t=tickets(nm); t=t[t.odds.notna()&t.filt]
    for N in [1,2,3,4,5,6,8,12]:
        s=t[t['rank']<=N]; g=s.groupby('race').agg(h=('hit','max'),pay=('pay','sum'))
        # proportional: stake ∝ p within top N, total N*100
        s=s.assign(w=s.p/s.groupby('race').p.transform('sum'))
        pr=(s.w*s.hit*s.pay).sum()/len(g)  # pay per 100 for total stake 100
        print(nm,N,f"的中率={g.h.mean():.3f} 均等回収率={g.pay.sum()/(len(g)*N*100):.3f} 確率比例回収率={pr/100:.3f}")
