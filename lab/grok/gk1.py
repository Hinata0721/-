# Grok案の検証：境界（8〜20位）の並べ替え＋金額の弱い傾け。本番は変えない
import numpy as np, pandas as pd, pickle, itertools, torch, sys
torch.manual_seed(0); np.random.seed(0)
P=pickle.load(open('/tmp/t8_P.pkl','rb'))
PERMS=np.array(list(itertools.permutations(range(6),3)))
F=pd.read_parquet('/home/claude/-/work/features.parquet',columns=['date','jcd','rno','lane','ex_time','ex_rank','ex_dev','weight','motor_2_dev','boat_2_dev','nat_win_dev','loc_win_dev','cls_n','rc_win','rc_top2','rc_top3','avg_st_dev','ser_pts_dev','f_rate','wind','wave'])
F['date']=pd.to_datetime(F.date)
BF=['ex_dev','ex_rank','weight','motor_2_dev','boat_2_dev','nat_win_dev','loc_win_dev','cls_n','rc_win','rc_top2','rc_top3','avg_st_dev','ser_pts_dev','f_rate']
F=F.sort_values(['date','jcd','rno','lane'])
F['weight']=(F.weight-52)/5; F['ex_rank']=(F.ex_rank-3.5)/1.7; F['cls_n']=F.cls_n-2
for c in BF: F[c]=F[c].astype(float).fillna(0).clip(-5,5)
G=F.groupby(['date','jcd','rno'])
def boat_mat(m):
    """レースごとに 6艇×特徴 の配列（展示前の値だけ。レースの実際の進入・STは使わない）"""
    key=pd.MultiIndex.from_arrays([pd.to_datetime(m.date),m.jcd.astype(int),m.rno.astype(int)])
    W=F.set_index(['date','jcd','rno','lane'])[BF]
    X=np.zeros((len(m),6,len(BF)),np.float32)
    idx=pd.MultiIndex.from_arrays([np.repeat(key.get_level_values(0),6),np.repeat(key.get_level_values(1),6),np.repeat(key.get_level_values(2),6),np.tile(np.arange(1,7),len(m))])
    v=W.reindex(idx).fillna(0).values.astype(np.float32).reshape(len(m),6,len(BF))
    return v
def cand(C):
    o=np.argsort(-C,1); return o[:,:7], o[:,7:20]
def feats(d,C,Xb):
    top7,c13=cand(C); n=len(C); lp=np.log(np.clip(np.take_along_axis(C,c13,1),1e-9,1))
    b=PERMS[c13]   # n,13,3
    fb=np.stack([Xb[np.arange(n)[:,None],b[:,:,k]] for k in range(3)],2)   # n,13,3,f
    lane=np.eye(6,dtype=np.float32)[b].reshape(n,13,18)
    rk=np.tile((np.arange(8,21)-14)/4,(n,1))[:,:,None]
    w=d['m'].wind.fillna(0).values[:,None,None].repeat(13,1)/4; wv=np.zeros_like(w)
    X=np.concatenate([lp[:,:,None]-lp.mean(1,keepdims=True)[:,:,None],rk,fb.reshape(n,13,-1),lane,w,wv],2).astype(np.float32)
    y=np.full(n,-1)
    for j in range(13): y[c13[:,j]==d['ci']]=j
    return top7,c13,X,y
class Net(torch.nn.Module):
    def __init__(s,f):
        super().__init__(); s.l1=torch.nn.Linear(f,32); s.l2=torch.nn.Linear(32,1)
        torch.nn.init.zeros_(s.l2.weight); torch.nn.init.zeros_(s.l2.bias)   # 何も足さない状態から
    def forward(s,x): return s.l2(torch.relu(s.l1(x))).squeeze(-1)
def bl(net,X,lp,y,lam):
    r=net(X); z=lp+r; ll=torch.nn.functional.cross_entropy(z,y); return ll+lam*(r**2).mean(), ll
if __name__=='__main__':
    AV,AT=P['A']; mV,mT=P['main']
    sel=lambda d,a,b: (pd.to_datetime(d['m'].date)>=a)&(pd.to_datetime(d['m'].date)<=b)
    def sub(d,msk):
        o={k:(v[msk] if isinstance(v,np.ndarray) else v) for k,v in d.items() if k!='m'}; o['m']=d['m'][msk].reset_index(drop=True); return o
    tr=[sub(AV,AV['ok']|True), sub(AT,sel(AT,'2025-01-01','2025-03-31').values)]
    es=sub(AT,sel(AT,'2025-04-01','2025-06-30').values)
    def pack(ds):
        Xs=[];LP=[];Y=[]
        for d in ds:
            Xb=boat_mat(d['m']); t7,c13,X,y=feats(d,d['C'],Xb); k=y>=0
            lp=np.log(np.clip(np.take_along_axis(d['C'],c13,1),1e-9,1))
            Xs.append(X[k]);LP.append(lp[k]);Y.append(y[k])
        return torch.tensor(np.concatenate(Xs)),torch.tensor(np.concatenate(LP),dtype=torch.float32),torch.tensor(np.concatenate(Y))
    Xtr,LPtr,Ytr=pack(tr); Xes,LPes,Yes=pack([es])
    print('学習（正解が8〜20位のレース）',len(Ytr),'止め時',len(Yes),flush=True)
    best=None
    for lam in (0.1,1.0):
        torch.manual_seed(0); net=Net(Xtr.shape[2]); opt=torch.optim.Adam(net.parameters(),1e-3,weight_decay=1e-4)
        base=torch.nn.functional.cross_entropy(LPes,Yes).item(); bv=base; bs=None; bad=0
        for ep in range(60):
            perm=torch.randperm(len(Ytr))
            for i in range(0,len(perm),512):
                j=perm[i:i+512]; loss,_=bl(net,Xtr[j],LPtr[j],Ytr[j],lam); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): _,v=bl(net,Xes,LPes,Yes,0)
            if v.item()<bv-1e-5: bv=v.item(); bs={k:x.clone() for k,x in net.state_dict().items()}; bad=0
            else: bad+=1
            if bad>=6: break
        print(f'罰則{lam} 止め時の対数損失 本番のまま{base:.4f} → {bv:.4f}（{ep+1}回）',flush=True)
        if bs is not None and (best is None or bv<best[0]): best=(bv,lam,bs)
    pickle.dump(dict(best=best,nf=Xtr.shape[2]),open('/tmp/eq/gk_net.pkl','wb'))
