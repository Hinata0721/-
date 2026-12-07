# 3か月ずつ先へずらす比べ直し（2026-12-07、ユーザー「2022から2026まで」）。
# 窓ごとに、本番の作り方（NN6回＋GBM3回）をその窓の検証より前で学習。混ぜた形はその本番の上に検証3か月で補正を学ぶ。
# 採点は次の3か月（どちらも学習・線決めに使っていない）。2026-01〜10-18 をつなげる
import numpy as np, pandas as pd, pickle, sys
exec(open('eq1.py').read().split('\nif __name__')[0])
def subd(d,msk):
    o=sub(d,msk,1.0); o["days"]=float(pd.Series(o["m"].date[o["ok"]]).nunique()); return o
dT=pd.to_datetime(T["m"].date); dV=pd.to_datetime(V["m"].date)
WIN=[('C',(V,(dV>='2025-10-01').values),('2026-01-01','2026-03-31'),'1〜3月'),
     ('W2',(T,((dT>='2026-01-01')&(dT<'2026-04-01')).values),('2026-04-01','2026-06-30'),'4〜6月'),
     ('W3',(T,((dT>='2026-04-01')&(dT<'2026-07-01')).values),('2026-07-01','2026-10-18'),'7〜10月')]
acc={}
def add(k,f,Tb):
    s=f['s']; a=acc.setdefault(k,dict(n=0,h=0,inv=0,ret=0,days=0,dl=[]))
    a['n']+=s.sum(); a['h']+=f['hit'][s].sum(); a['inv']+=f['inv'][s].sum(); a['ret']+=f['ret'][s].sum(); a['days']+=Tb['days']
    a['dl'].append(pd.DataFrame(dict(d=Tb["m"].date.values[s],pl=(f['ret']-f['inv'])[s],inv=f['inv'][s],ret=f['ret'][s],h=f['hit'][s].astype(int))))
for fold,(src,vm),(t0,t1),lab in WIN:
    Cn,kn=mixnpz(f'/tmp/lc/preds_{fold}_a.npz',f'/tmp/lc/preds_{fold}_b.npz',f'/tmp/lc/preds_{fold}_g.npz')
    CS,oks=align(src,Cn,kn); CT,okt=align(T,Cn,kn)
    tm=((dT>=t0)&(dT<=t1)).values
    Vb=subd(src,vm); Vb["C"]=CS[vm]; Tb=subd(T,tm); Tb["C"]=CT[tm]; Tr=subd(T,tm)
    assert not np.isnan(Vb["C"]).any() and not np.isnan(Tb["C"]).any()
    print(f'=== {lab}（学習は検証の前まで・検証 {Vb["days"]:.0f}日・採点 {Tb["days"]:.0f}日）',flush=True)
    f=show('今の本番（実物・2025-06まで学習）2乗',ev(Tr,Tr["C"],2,0.725745),Tr); add('実物',f,Tr)
    th=thr80(Vb,Vb["C"],np.ones(len(Vb["C"]),bool))
    f=show(f'本番の作りで学び直し 2乗 線{th:.4f}',ev(Tb,Tb["C"],2,th),Tb); add('本番2',f,Tb)
    f=show('本番の作りで学び直し 5乗',ev(Tb,Tb["C"],5,th),Tb); add('本番5',f,Tb)
    o=comps(Vb,Tb); MB=0.65*o['CH']+0.35*o['R3']; oV=comps(Vb,Vb); MV=0.65*oV['CH']+0.35*oV['R3']
    th2=th18(Vb,MV,np.ones(len(MV),bool),Vb["days"])
    f=show(f'混ぜた形（同じ本番＋検証3か月の補正）5乗 線{th2:.4f}',ev(Tb,MB,5,th2),Tb); add('混ぜ5',f,Tb)
    f=show('混ぜた形 2乗',ev(Tb,MB,2,th2),Tb); add('混ぜ2',f,Tb)
    # 同じR数で：本番の線を混ぜた形と同じレース数になるよう合わせる（検証期間で）
    c=np.sort(np.sort(Vb["C"],1)[:,::-1][:,:13].sum(1)[Vb["ok"]&(Vb["m"].wind.fillna(0).values<=4)])[::-1]
    nmix=int((np.sort(MV,1)[:,::-1][:,:13].sum(1)[Vb["ok"]&(Vb["m"].wind.fillna(0).values<=4)]>=th2).sum()); th3=c[min(nmix,len(c)-1)]
    f=show(f'本番の作り・混ぜた形と同じR数 5乗 線{th3:.4f}',ev(Tb,Tb["C"],5,th3),Tb); add('本番5同R',f,Tb)
print('=== 2026年1月〜10月18日の合計')
for k,a in acc.items():
    D=pd.concat(a['dl']); dy=D.groupby('d').pl.sum()
    print(f"{k:10s} {a['n']/a['days']:5.1f}R/日 的中{a['h']/a['n']*100:5.1f}% 回収{a['ret']/a['inv']*100:5.1f}% 収支{(a['ret']-a['inv'])/1e4:+7.1f}万 プラスの日{(dy>0).mean()*100:3.0f}%")
pickle.dump(acc,open('/tmp/eq/eq2.pkl','wb'))
# 日ごとのブートストラップ：混ぜた形5乗 − 学び直した本番2乗
def dd(k):
    D=pd.concat(acc[k]['dl']); return D.groupby('d')[['inv','ret','h']].sum().join(D.groupby('d').size().rename('n'))
A=dd('本番2'); B=dd('混ぜ5'); idx=sorted(set(A.index)|set(B.index)); A=A.reindex(idx,fill_value=0).values; B=B.reindex(idx,fill_value=0).values
rng=np.random.default_rng(0); R=[]
for _ in range(5000):
    i=rng.integers(0,len(idx),len(idx)); a=A[i].sum(0); b=B[i].sum(0); R.append([b[1]/b[0]-a[1]/a[0],b[2]/b[3]-a[2]/a[3]])
R=np.array(R)
for j,nm in enumerate(['回収の差','的中の差']): print(f"{nm}: 中央{np.median(R[:,j]):+.4f} 95%幅[{np.quantile(R[:,j],.025):+.4f},{np.quantile(R[:,j],.975):+.4f}] 混ぜた形が上の確率{(R[:,j]>0).mean():.3f}")
