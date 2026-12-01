import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
import pandas as pd, numpy as np, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0,ROOT + '/src/scripts')
from model import PERMS, wilson
from scrape_official import fetch, parse_odds3t
f=pd.read_parquet(ROOT + '/work/features.parquet',columns=['date','jcd','rno','lane','rc_n','motor_2','ex_time'])
g=f.groupby(['date','jcd','rno']).agg(rc_min=('rc_n','min'),motor_na=('motor_2',lambda s:s.isna().sum())).reset_index()
def stake(p, odds, budget, minpay):
    keep=list(range(len(p)))
    while keep:
        w=np.array([p[i] for i in keep]); w=w/w.sum()
        amt=np.maximum(100,np.round(budget*w/100)*100); tot=amt.sum()
        bad=[k for k,(i,a) in enumerate(zip(keep,amt)) if odds[i] is None or a*odds[i] < minpay*tot]
        if not bad: return keep, amt
        keep=[i for k,i in enumerate(keep) if k not in bad]
    return [], np.array([])
for nm in ['valid','test']:
    e=pd.read_pickle(ROOT + f'/work/extra_{nm}.pkl'); e=e[e.have]
    e=e[(e.axis_course==e.axis)&(e.parts_axis.fillna("")=="")&(e.wind_bi.fillna(0)<=4)]
    e=e.merge(g,on=['date','jcd','rno'],how='left')
    for lab,sub in [('v1.2',e),('+コース別成績が全艇あり',e[e.rc_min>=1])]:
        res={}
        for minpay in [None,0.9,1.0]:
            n=k=inv=pay=0; ntk=[]
            for _,x in sub.iterrows():
                o,_=parse_odds3t(fetch('odds3t',x.date.strftime('%Y%m%d'),int(x.jcd),int(x.rno)))
                cum=np.array(x.cum); p=np.diff(np.concatenate([[0],cum]))[:12]
                combos=['%d-%d-%d'%tuple(PERMS[i]+1) for i in x.order[:12]]
                od=[o.get(c) for c in combos]
                if minpay is None:
                    w=p/p.sum(); amt=np.maximum(100,np.round(2400*w/100)*100); keep=list(range(12))
                else:
                    keep,amt=stake(p,od,2400,minpay)
                if not keep: continue
                n+=1; ntk.append(len(keep)); inv+=amt.sum()
                for i,a in zip(keep,amt):
                    if combos[i]==x.tri: k+=1; pay+=a/100*x.tri_pay
            lo,hi=wilson(k,n)
            print(f"{nm} {lab:22s} 払戻下限={minpay} 予想R={n} 平均点数={np.mean(ntk):.1f} 的中率={k/n:.3f}({lo:.3f}-{hi:.3f}) 回収率={pay/inv:.3f}")
