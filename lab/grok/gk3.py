# 2026-01-01〜10-18 を1回だけ採点（ロックした設定 vs 12/9からの本番の決め方、同じ確率・同じレース）
exec(open('gk2.py').read().split("dV=pd.to_datetime")[0])
L=pickle.load(open('/tmp/eq/gk2.pkl','rb')); a,b=L['alpha'],L['beta']
dT=pd.to_datetime(mT['m'].date); lim=(dT<='2026-10-18').values&have
XbT=boat_mat(mT['m']) if a>0 else None
base=run(mT,MW,lim,0,0); new=run(mT,MW,lim,a,b,XbT)
nd=dT[mT['ok']&lim].dt.date.nunique()
for nm,f in (('12/9からの本番の決め方',base),(f'Grok案（alpha{a}・beta{b}）',new)):
    s=f['s']; inv=f['inv'][s].sum(); ret=f['ret'][s].sum()
    print(f"{nm:24s} {s.sum()/nd:.2f}R/日 的中{f['hit'][s].mean()*100:.2f}% 回収{ret/inv*100:.2f}% 収支{(ret-inv)/1e4:+.1f}万")
mo=dT.dt.month.values
print('月ごとの回収 本番→Grok案: '+' '.join(f"{m}月 {base['ret'][base['s']&(mo==m)].sum()/base['inv'][base['s']&(mo==m)].sum()*100:.1f}→{new['ret'][new['s']&(mo==m)].sum()/new['inv'][new['s']&(mo==m)].sum()*100:.1f}" for m in range(1,11)))
di=pd.Index(sorted(dT[base['s']|new['s']].dt.date.unique()))
def ds(f):
    s=f['s']; return pd.DataFrame(dict(d=dT[s].dt.date.values,i=f['inv'][s],r=f['ret'][s],h=f['hit'][s].astype(float),n=1.0)).groupby('d').sum().reindex(di,fill_value=0).values
A_=ds(base); B_=ds(new); rng=np.random.default_rng(0); RH=[];RR=[]
for _ in range(5000):
    i=rng.integers(0,len(di),len(di)); x=A_[i].sum(0); y=B_[i].sum(0)
    RR.append(y[1]/y[0]-x[1]/x[0]); RH.append(y[2]/y[3]-x[2]/x[3])
RR=np.array(RR); RH=np.array(RH)
print(f"的中の差 中央{np.median(RH)*100:+.2f}pt 95%[{np.quantile(RH,.025)*100:+.2f},{np.quantile(RH,.975)*100:+.2f}]")
print(f"回収の差 中央{np.median(RR)*100:+.2f}pt 95%[{np.quantile(RR,.025)*100:+.2f},{np.quantile(RR,.975)*100:+.2f}] 上の確率{(RR>0).mean():.2f}")
print("採用の条件（的中・回収の差の95%幅がどちらも0より上）:", bool(np.quantile(RH,.025)>0 and np.quantile(RR,.025)>0))
