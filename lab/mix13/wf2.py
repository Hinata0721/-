# wf1 の結果を 2026-01-01〜10-18 でまとめる。比べる相手：今の本番（2乗・0.725745）、今の本番で買い方だけ変えた形（5乗・0.7335）、最初の混ぜた形（補正は2025年7〜12月だけで学習・固定）
import numpy as np, pandas as pd, pickle, sys
exec(open('mx2.py').read().split('\nif __name__')[0])
WC=0.65; TM['MIX']=WC*TM['CH']+(1-WC)*TM['R3']
nV=len(V["C"]); wind=T["m"].wind.fillna(0).values; pay=T["m"].tri_pay.fillna(0).values; days=pd.to_datetime(T["m"].date)
lim=(days<='2026-10-18').values
def ev(C,a,thr,msk=None):
    t=np.argsort(-C,1)[:,:13]; p=np.take_along_axis(C,t,1); s=T["ok"]&(p.sum(1)>=thr)&(wind<=4)&lim
    if msk is not None: s&=msk
    w=p**a; w/=w.sum(1,keepdims=True); amt=np.maximum(100,np.round(3600*w/100)*100); hm=t==T["ci"][:,None]
    return dict(s=s,inv=amt.sum(1),ret=np.where(hm,amt,0).sum(1)/100*pay,hit=hm.any(1))
nd=days[T["ok"]&lim].dt.date.nunique()
def line(nm,f):
    s=f['s']; inv=f['inv'][s].sum(); ret=f['ret'][s].sum()
    dy=pd.Series((f['ret']-f['inv'])[s]).groupby(days[s].values).sum()
    print(f"{nm:44s} {s.sum()/nd:5.1f}R/日 的中{f['hit'][s].mean()*100:5.1f}% 回収{ret/inv*100:5.1f}% 収支{(ret-inv)/1e4:+7.1f}万 プラスの日{(dy>0).mean()*100:3.0f}%"); return f
F={}
F['本番']=line('今の本番（2乗）',ev(T["C"],2,0.725745))
F['本番5']=line('今の本番・買い方だけ変える（5乗・線0.7335）',ev(T["C"],5,0.7335))
F['最初']=line('最初の混ぜた形（補正は2025年7〜12月で固定）',ev(TM['MIX'],5,0.743196))
for mode,nm in (('3','補正を毎月・直前3か月で学び直し'),('6','補正を毎月・直前6か月で学び直し'),('all','補正を毎月・2025年7月から全部で学び直し'),('q6','補正を3か月ごと・直前6か月で学び直し')):
    try: o=pickle.load(open(f'/tmp/eq/wf_{mode}.pkl','rb'))
    except Exception as e: print(mode,'なし'); continue
    M=np.full_like(T["C"],1/120); have=np.zeros(len(M),bool)
    for k,v in o.items(): i=v['te']-nV; M[i]=v['MB']; have[i]=True
    F[mode]=line(nm,ev(M,5,0.743196,have))
pickle.dump({k:{kk:f[kk] for kk in ('s','inv','ret','hit')} for k,f in F.items()},open('/tmp/eq/wf2.pkl','wb'))
def boot(a_,b_):
    A,B=F[a_],F[b_]; di=pd.Index(sorted(days[T['ok']&lim].dt.date.unique()))
    def ds(f): s=f['s']; g=pd.DataFrame(dict(d=days[s].dt.date.values,i=f['inv'][s],r=f['ret'][s])).groupby('d').sum().reindex(di,fill_value=0); return g.values
    a=ds(A); b=ds(B); rng=np.random.default_rng(0); R=[]
    for _ in range(5000):
        i=rng.integers(0,len(di),len(di)); x=a[i].sum(0); y=b[i].sum(0); R.append(y[1]/y[0]-x[1]/x[0])
    R=np.array(R)
    mo=lambda f: pd.DataFrame(dict(m=days[f['s']].dt.month.values,i=f['inv'][f['s']],r=f['ret'][f['s']])).groupby('m').sum()
    ma,mb=mo(A),mo(B); w=int(((mb.r/mb.i)>(ma.r/ma.i)).sum())
    print(f"  {b_} − {a_}: 回収差 中央{np.median(R)*100:+.1f}pt 95%[{np.quantile(R,.025)*100:+.1f},{np.quantile(R,.975)*100:+.1f}] 上の確率{(R>0).mean():.2f} 月{w}/10")
print('--- 差の確かめ（相手は今の本番・買い方だけ変える）')
for k in F:
    if k not in ('本番','本番5'): boot('本番5',k)
