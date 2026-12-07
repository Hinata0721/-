# 13点の混ぜ方：S=2025H2 を2つに分け、片方で重み・閾値を決めてもう片方で試す（両方向を合算）
import numpy as np, pandas as pd, pickle, torch, sys
exec(open('lib.py').read())
S,TM,h=pickle.load(open('/tmp/mx1.pkl','rb')); V,T=P['main']
BR=pd.read_parquet('/home/claude/-/work/b_races.parquet',columns=['date','jcd','rno']) if False else None
def lg(C): return np.log(np.clip(C,1e-9,1))
def norm(L): L=L-L.max(1,keepdims=True); E=np.exp(L); return E/E.sum(1,keepdims=True)
def sub(d,msk,frac):
    o={k:(v[msk] if isinstance(v,np.ndarray) else v) for k,v in d.items()}; o["m"]=d["m"][msk].reset_index(drop=True); o["days"]=d["days"]*frac; return o
HA=[sub(V,h,h.mean()),sub(V,~h,(~h).mean())]; MS=[h,~h]
def ev_counts(F,E,CF,CE,K=13,a=5,mult=None):
    tF=np.argsort(-CF,1)[:,:K]; th=np.sort(np.take_along_axis(CF,tF,1).sum(1)[F["ok"]])[::-1][int(18*F["days"])]
    tE=np.argsort(-CE,1)[:,:K]; p=np.take_along_axis(CE,tE,1); s=E["ok"]&(p.sum(1)>th)
    w=p**a
    if mult is not None: w=w*mult[None,:]
    w/=w.sum(1,keepdims=True); amt=np.maximum(100,np.round(3600*w/100)*100); hm=tE==E["ci"][:,None]
    ret=np.where(hm,amt,0).sum(1)/100*E["m"].tri_pay.fillna(0).values
    return np.array([s.sum(),hm.any(1)[s].sum(),amt.sum(1)[s].sum(),ret[s].sum(),E["days"]])
def oof_eval(Cfull,**kw):
    """Cfull: S全体の確率（各半分は反対側で学んだもの）。閾値は反対側で決める"""
    r=0
    for i in (0,1): r=r+ev_counts(HA[1-i],HA[i],Cfull[MS[1-i]],Cfull[MS[i]],**kw)
    return r
def line(nm,C,**kw):
    r=oof_eval(C,**kw); print(f'{nm:40s} LL {ll(V,C):.4f}  R/日 {r[0]/r[4]:5.1f} 的中 {r[1]/r[0]:.4f} 回収 {r[3]/r[2]:.3f}',flush=True); return r
def racef(d,C0):
    t=np.sort(C0,1)[:,::-1]; w1=C0[:,:20].sum(1)
    rno=d["m"].rno.values.astype(float); wind=d["m"].wind.fillna(0).values.astype(float)
    return np.stack([t[:,:13].sum(1),w1,wind/4,(rno-6.5)/3.5,-(C0*np.log(C0+1e-12)).sum(1)/3],1).astype(np.float32)
def fit_logblend(Ls,y,ok,F=None,l2=1e-3,linear=False):
    L=torch.tensor(np.stack(Ls,0)[:,ok],dtype=torch.float32); yt=torch.tensor(y[ok]); k=len(Ls)
    w=torch.zeros(k,requires_grad=True); G=torch.zeros(k,F.shape[1] if F is not None else 1,requires_grad=True)
    with torch.no_grad(): w[:]=1.0/k
    Ft=torch.tensor(F[ok]) if F is not None else None
    ps=[w,G] if F is not None else [w]; o=torch.optim.LBFGS(ps,max_iter=300,line_search_fn='strong_wolfe')
    def wts():
        if Ft is None: return w[:,None].expand(k,L.shape[1])
        return w[:,None]+G@Ft.T
    def cl():
        o.zero_grad(); W=wts()
        if linear:
            A=torch.softmax(W,0); lp=torch.logsumexp(torch.log(A)[:,:,None]+torch.log_softmax(L,2),0); loss=-lp[torch.arange(len(yt)),yt].mean()
        else: loss=torch.nn.functional.cross_entropy((W[:,:,None]*L).sum(0),yt)
        loss=loss+l2*(G**2).sum(); loss.backward(); return loss
    o.step(cl); return w.detach().numpy(),G.detach().numpy()
def apply(Ls,w,G,F=None,linear=False):
    L=np.stack(Ls,0); W=w[:,None]+(G@F.T if F is not None else 0)
    if linear: A=np.exp(W-W.max(0)); A/=A.sum(0); return (A[:,:,None]*np.stack([norm(l) for l in Ls],0)).sum(0)
    return norm((W[:,:,None]*L).sum(0))
def oof_blend(names,gate=False,linear=False,l2=1e-3):
    Ls=[lg(S[n]) for n in names]; F=racef(V,S['C']) if gate else None; out=np.zeros_like(V["C"]); ws=[]
    for i in (0,1):
        fm,tm=MS[1-i],MS[i]; ok=V["ok"]&(V["ci"]>=0)&fm
        w,G=fit_logblend(Ls,V["ci"],ok,F,l2,linear)
        out[tm]=apply([l[tm] for l in Ls],w,G,F[tm] if gate else None,linear); ws.append(np.round(w,2))
    return out,ws
if __name__=="__main__":
    print('--- 部品ひとつずつ'); 
    for n in ('C','R3','CH','BE','lgb_all','cat_all','nn_all'): line(n,S[n])
    print('--- 対数の平均（重みは反対側の半分で決める）')
    for names in (['CH','R3'],['BE','R3'],['CH','BE','R3'],['BE','lgb_all'],['BE','cat_all','nn_all'],['BE','R3','lgb_all','xgb_all','cat_all','nn_all'],['C','R3','CH','BE','lgb_all','xgb_all','cat_all','nn_all']):
        C,ws=oof_blend(names); line('log '+'+'.join(names),C); print('   重み',ws)
    print('--- 確率の平均')
    for names in (['CH','R3'],['BE','R3'],['BE','cat_all','nn_all'],['C','R3','CH','BE','lgb_all','xgb_all','cat_all','nn_all']):
        C,ws=oof_blend(names,linear=True); line('lin '+'+'.join(names),C); print('   重み',ws)
    print('--- レースの性質で重みが変わる（2段目）')
    for names in (['BE','R3'],['BE','R3','cat_all','nn_all'],['C','R3','CH','BE','lgb_all','xgb_all','cat_all','nn_all']):
        C,ws=oof_blend(names,gate=True); line('gate '+'+'.join(names),C)
    pickle.dump(None,open('/tmp/mx2.done','wb'))
