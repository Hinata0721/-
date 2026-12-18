# Grok案：設定（alpha・beta）を2025年下期の片側で選び反対側で確かめ、2026年を1回だけ採点
import numpy as np, pandas as pd, pickle, torch
exec(open('gk1.py').read().split("if __name__=='__main__':")[0])
AV,AT=P['A']; mV,mT=P['main']
S,TM_,h=pickle.load(open('/tmp/mx1.pkl','rb')); nV=len(mV['C'])
VB=0.65*S['CH']+0.35*S['R3']; VB=VB/VB.sum(1,keepdims=True)
o=pickle.load(open('/tmp/eq/wf_all.pkl','rb'))
MW=np.full_like(mT['C'],1/120); have=np.zeros(len(MW),bool)
for k,v in o.items(): i=v['te']-nV; MW[i]=v['MB']; have[i]=True
nb=pickle.load(open('/tmp/eq/gk_net.pkl','rb')); bv,lam,st=nb['best']; net=Net(nb['nf']); net.load_state_dict(st); net.eval()
print('使う罰則',lam)
# その月より前の確定オッズの、場×出目の中央値（全場の中央値へ縮める）
allm=pd.concat([d['m'].assign(src=i) for i,d in enumerate((AV,AT,mV,mT))],ignore_index=True)
allA=np.concatenate([d['A'] for d in (AV,AT,mV,mT)]); allm['mon']=pd.to_datetime(allm.date).dt.to_period('M')
mons=sorted(allm.mon.unique()); MED={}
K=30
for mo in mons:
    prev=(allm.mon<mo).values
    if prev.sum()<1000: continue
    A_=allA[prev]; jc=allm.jcd.values[prev]
    gl=np.nanmedian(A_,0)
    tab=np.zeros((25,120))
    for j in range(1,25):
        x=A_[jc==j]; n=np.isfinite(x).sum(0); md=np.where(n>0,np.nanmedian(np.where(np.isfinite(x),x,np.nan),0),gl) if len(x) else gl
        tab[j]=(n*md+K*gl)/(n+K)
    MED[mo]=tab
print('確定オッズの中央値を作った月',len(MED),min(MED),max(MED))
TH=0.7545761571086662
def run(d,C,msk,alpha,beta,Xb=None):
    n=len(C); o=np.argsort(-C,1); top7=o[:,:7]; c13=o[:,7:20]
    if alpha>0:
        _,_,X,_=feats(d,C,Xb)
        with torch.no_grad(): r=np.concatenate([net(torch.tensor(X[i:i+20000])).numpy() for i in range(0,n,20000)])
        lp=np.log(np.clip(np.take_along_axis(C,c13,1),1e-9,1))
        oo=np.argsort(-(lp+alpha*r),1)[:,:6]; add=np.take_along_axis(c13,oo,1)
    else: add=c13[:,:6]
    t=np.concatenate([top7,add],1); p=np.take_along_axis(C,t,1)
    conf=np.take_along_axis(C,o[:,:13],1).sum(1)   # レースの選び方は本番のまま
    s=d['ok']&(conf>=TH)&(d['m'].wind.fillna(0).values<=4)&msk
    w=p**5
    if beta!=0:
        mo=pd.to_datetime(d['m'].date).dt.to_period('M').values; jc=d['m'].jcd.astype(int).values
        md=np.stack([MED[m][j] if m in MED else np.ones(120) for m,j in zip(mo,jc)])
        mm=np.take_along_axis(md,t,1); g=(p*mm/75)**beta; w=w*g
    w=w/w.sum(1,keepdims=True); rest=36-13; x=w*rest; b=np.floor(x); rem=x-b; left=(rest-b.sum(1)).astype(int)
    oo=np.argsort(-np.round(rem,9),1,kind='stable'); add_=np.zeros_like(b)
    for i in range(n): add_[i,oo[i,:left[i]]]=1
    amt=100*(1+b+add_); hm=t==d['ci'][:,None]; pay=d['m'].tri_pay.fillna(0).values
    return dict(s=s,inv=amt.sum(1),ret=np.where(hm,amt,0).sum(1)/100*pay,hit=hm.any(1),date=pd.to_datetime(d['m'].date).values)
def sm(f,msk=None):
    s=f['s'] if msk is None else f['s']&msk
    return s.sum(),f['hit'][s].mean(),f['ret'][s].sum()/f['inv'][s].sum()
dV=pd.to_datetime(mV['m'].date); q3=(dV<'2025-10-01').values; q4=~q3
XbV=boat_mat(mV['m'])
AL=(0,0.25,0.5,1.0); BE=(0,0.25,0.5,1.0)
R={}
for a in AL:
    for b in BE: R[(a,b)]=run(mV,VB,np.ones(len(VB),bool),a,b,XbV)
print('--- 2025年下期（Q3=7〜9月 / Q4=10〜12月）')
for k,f in R.items():
    n3,h3,r3=sm(f,q3); n4,h4,r4=sm(f,q4); print(f'alpha{k[0]} beta{k[1]}  Q3 {n3}R 的中{h3*100:.2f}% 回収{r3*100:.2f}% | Q4 {n4}R 的中{h4*100:.2f}% 回収{r4*100:.2f}%')
def pick(side,other):
    # 並べ替え alpha は的中で、傾け beta は回収で選ぶ。反対側で alpha=0・beta=0 より落ちたら 0
    a=max(AL,key=lambda a:(sm(R[(a,0)],side)[1],-a)); b=max(BE,key=lambda b:(sm(R[(0,b)],side)[2],-b))
    if sm(R[(a,0)],other)[1]<sm(R[(0,0)],other)[1]: a=0
    if sm(R[(0,b)],other)[2]<sm(R[(0,0)],other)[2]: b=0
    return a,b
p1=pick(q3,q4); p2=pick(q4,q3); print('Q3で選びQ4で確認',p1,'Q4で選びQ3で確認',p2)
alpha=p1[0] if (p1[0]>0 and p2[0]>0) else 0; alpha=min(p1[0],p2[0]) if alpha else 0
beta=min(p1[1],p2[1]) if (p1[1]>0 and p2[1]>0) else 0
print('ロックした設定 alpha',alpha,'beta',beta)
pickle.dump(dict(alpha=alpha,beta=beta,R={k:{kk:v[kk] for kk in ('s','inv','ret','hit')} for k,v in R.items()}),open('/tmp/eq/gk2.pkl','wb'))
