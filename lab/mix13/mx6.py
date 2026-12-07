# 2026年(main.T)で1回だけ採点。重み・閾値は S=2025H2（反対側の半分で学んだ予想）だけで決める
import lightgbm as lgb
exec(open('mx2.py').read().split('\nif __name__')[0])
S.update(pickle.load(open('/tmp/mx3_S.pkl','rb')))
ok=V["ok"]&(V["ci"]>=0); ci=np.maximum(V["ci"],0); R={}
def full(names,gate=False,linear=False):
    Ls=[lg(S[n]) for n in names]; F=racef(V,S['C']) if gate else None
    w,G=fit_logblend(Ls,V["ci"],ok,F,1e-3,linear); FT=racef(T,TM['C']) if gate else None
    return apply([lg(TM[n]) for n in names],w,G,FT,linear),w
TM['BRL'],w=full(['BE','R3'],linear=True); print('BRL weights',w)
ALL8=['C','R3','CH','BE','lgb_all','xgb_all','cat_all','nn_all']
TM['G8'],_=full(ALL8,gate=True); TM['L8'],_=full(ALL8); S['L8'],_=oof_blend(ALL8)
cand=['C','R3','BE','BRL']
def selF(d,D): return np.concatenate([racef(d,D['C']),d["m"].jcd.values.astype(float)[:,None]]+[np.sort(D[n],1)[:,::-1][:,:3] for n in cand],1)
LP=np.stack([lg(S[n])[np.arange(len(ci)),ci] for n in cand],1)
b=lgb.train(dict(objective='multiclass',num_class=4,learning_rate=0.03,num_leaves=15,min_data_in_leaf=200,verbose=-1),lgb.Dataset(selF(V,S)[ok],LP.argmax(1)[ok]),300)
pr=b.predict(selF(T,TM)); TM['SEL']=(pr.T[:,:,None]*np.stack([TM[n] for n in cand],0)).sum(0)
# S側の SEL（閾値用）
F=selF(V,S); soft=np.zeros_like(V["C"])
for i in (0,1):
    fm,tm=MS[1-i]&ok,MS[i]; bb=lgb.train(dict(objective='multiclass',num_class=4,learning_rate=0.03,num_leaves=15,min_data_in_leaf=200,verbose=-1),lgb.Dataset(F[fm],LP.argmax(1)[fm]),300)
    soft[tm]=(bb.predict(F[tm]).T[:,:,None]*np.stack([S[n][tm] for n in cand],0)).sum(0)
S['SEL']=soft
mon=T["m"].date.dt.month.values
def score(nm,K=13,a=5):
    CF,CE=S[nm],TM[nm]; tF=np.argsort(-CF,1)[:,:K]; th=np.sort(np.take_along_axis(CF,tF,1).sum(1)[V["ok"]])[::-1][int(18*V["days"])]
    tE=np.argsort(-CE,1)[:,:K]; p=np.take_along_axis(CE,tE,1); s=T["ok"]&(p.sum(1)>th)
    # 1日18Rに合わせた版（2026側の分布で閾値を合わせる＝参考）
    w=p**a; w/=w.sum(1,keepdims=True); amt=np.maximum(100,np.round(3600*w/100)*100); hm=tE==T["ci"][:,None]
    ret=np.where(hm,amt,0).sum(1)/100*T["m"].tri_pay.fillna(0).values
    th2=np.sort(p.sum(1)[T["ok"]])[::-1][int(18*T["days"])]; s2=T["ok"]&(p.sum(1)>th2)
    print(f'{nm:5s} LL {ll(T,CE):.4f} | Sの閾値: R/日 {s.sum()/T["days"]:5.1f} 的中 {hm.any(1)[s].mean():.4f} 回収 {ret[s].sum()/amt.sum(1)[s].sum():.3f} | 18R/日ぴったり: 的中 {hm.any(1)[s2].mean():.4f} 回収 {ret[s2].sum()/amt.sum(1)[s2].sum():.3f}',flush=True)
for nm in ('C','R3','CH','BE','BRL','SEL','G8','L8'): score(nm)
pickle.dump({k:TM[k] for k in ('BRL','SEL','G8','L8')},open('/tmp/mx6_T.pkl','wb'))
