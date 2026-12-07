# 13点の混ぜ方の研究：部品をそろえる。選ぶ場所 S=2025H2（Jul–Sep / Oct–Dec の2分割で互いに予想＝全部が学習に使っていない予想）、採点は 2026（2025H2全部で学んだ部品）
import numpy as np, pandas as pd, pickle, os, sys, time
exec(open('s2.py').read().split('\nif __name__')[0])
def sub(d,msk,frac):
    o={k:(v[msk] if isinstance(v,np.ndarray) else v) for k,v in d.items()}
    o["m"]=d["m"][msk].reset_index(drop=True); o["days"]=d["days"]*frac; return o
def comps(V,T):
    out={}
    XV,XT=build(V,['fe','wind','tr']),build(T,['fe','wind','tr']); lV=np.log(np.clip(V["C"],1e-9,1)); lT=np.log(np.clip(T["C"],1e-9,1)); k=XV.shape[2]; ok=V["ok"]&(V["ci"]>=0)
    w=fit(XV[ok],lV[ok],V["ci"][ok],3,1e-3); out['R3']=norm(score(w,XT,lT,k,3))
    out['CH']=runx(V,T,[])[1]
    out['BE']=runx(V,T,BEST)[1]
    return out
if __name__=="__main__":
    V,T=P['main']; h=(V["m"].date<'2025-10-01').values
    a=sub(V,h,h.mean()); b=sub(V,~h,(~h).mean())
    t0=time.time(); S={}
    oa=comps(b,a); print('half1 done',time.time()-t0,flush=True)
    ob=comps(a,b); print('half2 done',time.time()-t0,flush=True)
    for k in oa:
        X=np.zeros_like(V["C"]); X[h]=oa[k]; X[~h]=ob[k]; S[k]=X
    Tm=comps(V,T); print('full done',time.time()-t0,flush=True)
    for n in ('lgb_all','xgb_all','cat_all','nn_all','lgb_base'):
        CV,CT=pickle.load(open(f'/tmp/mdl_{n}_main.pkl','rb')); S[n]=CV.astype(np.float64); Tm[n]=CT.astype(np.float64)
    S['C']=V["C"]; Tm['C']=T["C"]
    pickle.dump((S,Tm,h),open('/tmp/mx1.pkl','wb'))
    for k in S: print(k,'S LL %.4f'%ll(V,S[k]),flush=True)
