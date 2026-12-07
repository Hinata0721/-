# 同じデータ量での比べ直し（2026-12-07、ユーザー「今のやつって2023からとってるんじゃないの」）
# 今の本番は 2022-01〜2025-06 で学習。混ぜた形の補正は 2025-07〜12 で学習 → 混ぜた形の方が新しい結果を使っていた。
# 期間C：本番の作り方で 2022-01〜2025-09 を学習（2025-10〜12 は検証）。その上に 2025-10〜12 で補正を学んだ混ぜた形と、同じ条件で 2026 を比べる
import numpy as np, pandas as pd, pickle, sys, os
exec(open('mx1.py').read().split('\nif __name__')[0])
V,T=P['main']
def lgz(p): return np.log(np.clip(np.load(p)["C"].astype(np.float32),1e-9,1))
def mixnpz(a,b,g):
    za=np.load(a); LE=(lgz(a)+lgz(b))/2; LG=lgz(g); L=0.5*LE+0.5*LG; L=L-L.max(1,keepdims=True); C=np.exp(L); C/=C.sum(1,keepdims=True)
    key=pd.DataFrame(dict(date=za["date"],jcd=za["jcd"].astype(int),rno=za["rno"].astype(int),i=np.arange(len(C))))
    return C,key
def align(d,C,key):
    m=d["m"]; k=pd.DataFrame(dict(date=pd.to_datetime(m.date).dt.strftime('%Y%m%d').astype(int).values,jcd=m.jcd.astype(int).values,rno=m.rno.astype(int).values))
    j=k.merge(key,on=['date','jcd','rno'],how='left'); ok=j.i.notna().values
    X=np.full_like(d["C"],np.nan,dtype=np.float64); X[ok]=C[j.i.values[ok].astype(int)]; return X,ok
wind=T["m"].wind.fillna(0).values.astype(float); pay=T["m"].tri_pay.fillna(0).values
def ev(d,C,a,thr,msk=None):
    t=np.argsort(-C,1)[:,:13]; p=np.take_along_axis(C,t,1); w_=d["m"].wind.fillna(0).values
    s=d["ok"]&(p.sum(1)>=thr)&(w_<=4)
    if msk is not None: s&=msk
    w=p**a; w/=w.sum(1,keepdims=True); amt=np.maximum(100,np.round(3600*w/100)*100); hm=t==d["ci"][:,None]
    ret=np.where(hm,amt,0).sum(1)/100*d["m"].tri_pay.fillna(0).values
    return dict(s=s,inv=amt.sum(1),ret=ret,hit=hm.any(1))
def show(nm,f,d):
    s=f['s']; inv=f['inv'][s].sum(); ret=f['ret'][s].sum()
    print(f"{nm:34s} {s.sum()/d['days']:5.1f}R/日 的中{f['hit'][s].mean()*100:5.1f}% 回収{ret/inv*100:5.1f}% 収支{(ret-inv)/1e4:+7.1f}万",flush=True); return f
def thr80(d,C,msk):
    # 本番の決め方：検証期間で的中80%になる13点の確率の合計の線（風速4m以下）
    t=np.argsort(-C,1)[:,:13]; p=np.take_along_axis(C,t,1).sum(1); h=(t==d["ci"][:,None]).any(1)
    m=msk&d["ok"]&(d["m"].wind.fillna(0).values<=4); o=np.argsort(-p[m]); cum=np.cumsum(h[m][o])/np.arange(1,m.sum()+1)
    idx=np.where(cum>=0.8)[0]; return p[m][o][idx.max()]
def th18(d,C,msk,days):
    c=np.sort(C,1)[:,::-1][:,:13].sum(1)[msk&d["ok"]]; return np.sort(c)[::-1][int(18*days)]
def blend_on(base_V,base_T,vmask,label):
    """vmask の期間で、base の上に連鎖・改良形の補正を学び、2026 を予想して 0.65:0.35 で混ぜる"""
    days=V["days"]*vmask.mean()
    Vb=sub(V,vmask,vmask.mean()); Vb["C"]=base_V[vmask]; Tb=dict(T); Tb["C"]=base_T
    o=comps(Vb,Tb); M=0.65*o['CH']+0.35*o['R3']
    # 基準：検証期間で1日18R（補正は同じ期間で学んだ予想なので、R数を合わせた比較も出す）
    oV=comps(Vb,Vb); MV=0.65*oV['CH']+0.35*oV['R3']
    th=th18(Vb,MV,np.ones(len(MV),bool),days)
    return M,th
if __name__=="__main__":
    mode=sys.argv[1] if len(sys.argv)>1 else 'orig'
    Co,ko=mixnpz('/tmp/lc/preds_o_a.npz','/tmp/lc/preds_o_b.npz','/tmp/lc/preds_o_g.npz')
    COV,okv=align(V,Co,ko); COT,okt=align(T,Co,ko); print('元の作り（6+3回）の行の一致',okv.mean(),okt.mean(),'本番Cとの差',np.nanmax(np.abs(COT-T["C"])))
    q4=(V["m"].date>='2025-10-01').values
    R={}
    R['本番（実物・30+9回）']=show('本番（実物・30+9回）2乗',ev(T,T["C"],2,0.725745),T)
    tho=thr80(V,COV,np.ones(len(COV),bool)); R['元6+3']=show(f'本番（元の作り6+3回）2乗 線{tho:.4f}',ev(T,COT,2,tho),T)
    show('本番（元の作り6+3回）5乗',ev(T,COT,5,tho),T)
    if mode=='new':
        Cn,kn=mixnpz('/tmp/lc/preds_n_a.npz','/tmp/lc/preds_n_b.npz','/tmp/lc/preds_n_g.npz')
        CNV,_=align(V,Cn,kn); CNT,okn=align(T,Cn,kn); print('期間Cの行の一致',okn.mean())
        thn=thr80(V,CNV,q4); 
        R['新本番2']=show(f'本番（2025-09まで学び直し）2乗 線{thn:.4f}',ev(T,CNT,2,thn),T)
        R['新本番5']=show('本番（2025-09まで学び直し）5乗',ev(T,CNT,5,thn),T)
        MB,th=blend_on(np.nan_to_num(CNV,nan=1/120),CNT,q4,'new')
        R['新混ぜ']=show(f'混ぜた形（学び直した本番＋10〜12月の補正）5乗 線{th:.4f}',ev(T,MB,5,th),T)
        pickle.dump(dict(CNT=CNT,CNV=CNV,M=MB,th=th,thn=thn),open('/tmp/eq/new.pkl','wb'))
    # 元の本番の上に、10〜12月だけで補正を学んだ混ぜた形（補正の期間の短さの影響を見る）
    M2,th2=blend_on(V["C"],T["C"],q4,'orig')
    show(f'混ぜた形（元の本番＋10〜12月だけの補正）5乗 線{th2:.4f}',ev(T,M2,5,th2),T)
    pickle.dump(dict(M2=M2,th2=th2,COT=COT,tho=tho),open(f'/tmp/eq/{mode}.pkl','wb')) if mode=='orig' else None
