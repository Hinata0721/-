# 複数本の平均（ブートストラップで連鎖＋強さを何本も学び、平均する）
exec(open('mx1.py').read().split('\nif __name__')[0])
import torch
def bag(V,T,cols,nb=6):
    acc=0; ok=V["ok"]&(V["ci"]>=0); idx=np.where(ok)[0]
    for s in range(nb):
        rng=np.random.default_rng(s); torch.manual_seed(s); b=rng.choice(idx,len(idx),replace=True)
        msk=np.zeros(len(ok),bool); cnt=np.bincount(b,minlength=len(ok)); 
        Vb={k:(np.repeat(v,cnt,0) if isinstance(v,np.ndarray) else v) for k,v in V.items()}; Vb["m"]=V["m"].loc[np.repeat(np.arange(len(ok)),cnt)].reset_index(drop=True)
        acc=acc+np.log(np.clip(runx(Vb,T,cols)[1],1e-12,1))
    return norm(acc/nb)
if __name__=="__main__":
    V,T=P['main']; h=(V["m"].date<'2025-10-01').values; a=sub(V,h,h.mean()); b=sub(V,~h,(~h).mean())
    out={}
    for nm,cols in (('CHb',[]),('BEb',BEST)):
        X=np.zeros_like(V["C"]); X[h]=bag(b,a,cols); X[~h]=bag(a,b,cols); out[nm]=X; print(nm,'done',flush=True)
    pickle.dump(out,open('/tmp/mx4_S.pkl','wb'))
