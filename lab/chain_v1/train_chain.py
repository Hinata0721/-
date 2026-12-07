# 連鎖モデル（chain_v1）の重みを作る：学習 2025-07〜2026-11（main V+T）。検証用に 2025H2 だけで学んだ版で 2026 を採点した結果も出す
import numpy as np, pandas as pd, json, sys, torch
exec(open('x80.py').read().split('\nif __name__')[0])
R3=json.load(open('/home/claude/-/work/rec_v3.json'))
NC=["f180","acc365","st10","st10sd","xst","mv","tilt"]; DV={"f180","acc365","st10","st10sd","xst","tilt"}
def feats(d,sds):
    m=d["m"][["date","jcd","rno"]].copy(); m["i"]=np.arange(len(m)); n=len(m)
    x=m.merge(F1,on=["date","jcd","rno"],how="inner"); A=np.zeros((n,6,9)); li=x.lane.astype(int).values-1; ii=x.i.values
    for kk,(c,sd) in enumerate(zip(R3["fe"],R3["fe_sd"])): A[ii,li,kk]=np.nan_to_num(x[c].astype(float).values/sd)
    x=m.merge(F2,on=["date","jcd","rno"],how="inner").dropna(subset=["lane"]); B=np.zeros((n,6,4)); li=x.lane.astype(int).values-1; ii=x.i.values
    B[ii,li,0]=np.nan_to_num(x.mt_dev.values/0.034); B[ii,li,1]=np.nan_to_num(x.fr_rate.values/0.056); B[ii,li,3]=np.nan_to_num(x.sh_avg.values/0.13)
    for l in range(5): B[:,l,2]=B[:,l+1:,1].max(1)
    L=np.zeros((n,6,5))
    for l in range(1,6): L[:,l,l-1]=1
    Wd=L*(d["m"].wind.fillna(0).values.astype(float)[:,None,None]/4)
    x=m.merge(NF,on=["date","jcd","rno"],how="inner"); E=np.zeros((n,6,len(NC))); li=x.lane.astype(int).values-1; ii=x.i.values
    for j,c in enumerate(NC):
        v=x[c].astype(float)
        if c in DV: v=v-x.groupby(["date","jcd","rno"])[c].transform("mean")
        if c not in sds: sds[c]=float(np.nanstd(v))+1e-9
        E[ii,li,j]=np.nan_to_num(v.values/sds[c])
    return np.concatenate([A,B,L,Wd,E],2).astype(np.float32)
def cat(a,b):
    o={}
    for kk in ("C","ci","ok"): o[kk]=np.concatenate([a[kk],b[kk]])
    o["m"]=pd.concat([a["m"],b["m"]],ignore_index=True); o["days"]=a["days"]+b["days"]; return o
def fitd(D,sds):
    X=feats(D,sds); lc=np.log(np.clip(D["C"],1e-9,1)).astype(np.float32); w=wtype(D); ok=D["ok"]&(D["ci"]>=0)
    return tfit(X[ok],lc[ok],D["ci"][ok],w[ok],('pair','pairw')),X,lc,w
V,T=P['main']
# 検証（2025H2で学んで2026を採点）
sds={}; m1,XV,lV,wV=fitd(V,sds); XT=feats(T,sds); lT=np.log(np.clip(T["C"],1e-9,1)).astype(np.float32); wT=wtype(T)
CV,CT=tpred(m1,XV,lV,wV),tpred(m1,XT,lT,wT)
for K in (13,20):
    tV=np.argsort(-CV,1)[:,:K]; th=np.sort(np.take_along_axis(CV,tV,1).sum(1)[V["ok"]])[::-1][int(18*V["days"])]
    tT=np.argsort(-CT,1)[:,:K]; p=np.take_along_axis(CT,tT,1); s=T["ok"]&(p.sum(1)>th)
    w=p**5; w/=w.sum(1,keepdims=True); amt=np.maximum(100,np.round(3600*w/100)*100); hm=tT==T["ci"][:,None]
    ret=np.where(hm,amt,0).sum(1)/100*T["m"].tri_pay.fillna(0).values
    print(f'検証 {K}点: R/日 {s.sum()/T["days"]:.1f} 的中 {hm.any(1)[s].mean():.4f} 回収 {ret[s].sum()/amt.sum(1)[s].sum():.3f} LL {ll(T,CT):.4f}',flush=True)
# 本番の記録用（2025-07〜2026-11 で学ぶ）
D=cat(V,T); sds={}; m2,XD,lD,wD=fitd(D,sds); CD=tpred(m2,XD,lD,wD)
isT=(D["m"].date>='2026-01-01').values; thr={}
for K in (13,20):
    c=np.sort(CD,1)[:,::-1][:,:K].sum(1); okT=D["ok"]&isT; thr[str(K)]=float(np.sort(c[okT])[::-1][int(18*T["days"])])
g=lambda t: t.detach().numpy().astype(float).round(6).tolist()
WTm=pd.read_parquet('/home/claude/-/work/features.parquet',columns=['jcd','v_water']).drop_duplicates('jcd')
J=dict(version="chain_v1",note="2026-12-08 並行記録（表示・購入に使わない）。src/scripts/chain_v1.py",fe=R3["fe"],fe_sd=R3["fe_sd"],tr_scale=R3["tr_scale"],
       k=int(XD.shape[2]),layout="fe(9) tr(4) lane2-6 wind/4*lane2-6 "+" ".join(NC),nf_sd={c:sds[c] for c in NC},
       alpha=float(m2.a.item()),W=g(m2.W),T12=g(m2.T12),T23=g(m2.T23),T13=g(m2.T13),TW=g(m2.TW),
       water={str(int(j)):int(v) for j,v in zip(WTm.jcd,WTm.v_water)},thr=thr,power=5,budget=3600,max_wind=4,
       train="main V+T 2025-07-01..2026-11-30, l2=1e-3, torch LBFGS")
json.dump(J,open('/tmp/chain_v1.json','w'),ensure_ascii=False)
np.save('/tmp/chain_v1_CD.npy',CD.astype(np.float32)); D["m"].to_parquet('/tmp/chain_v1_m.parquet')
print('thr',thr,'alpha',J["alpha"],'k',J["k"])
