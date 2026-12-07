# 3連単だけ：1着→2着→3着の連鎖（条件付き）補正。選ぶのは A,B（T=2025H1,2025H2）、main(2026)は最後に1回だけ
import numpy as np, pandas as pd, sys, torch
exec(open('x23.py').read().split('res={}')[0])
torch.set_num_threads(4)
NF=pd.read_parquet('/tmp/newf3.parquet'); NF["date"]=pd.to_datetime(NF.date)
PV=pd.read_parquet('/tmp/prev.parquet'); PV["date"]=pd.to_datetime(PV.date); PV["mv"]=(PV.lane-PV.xc).clip(-3,3)
NF=NF.merge(PV[["date","jcd","rno","lane","xst","mv","tilt","wadj"]],on=["date","jcd","rno","lane"],how="left")
NCOL=["f180","acc365","st10","st10sd","xst","mv","tilt","wadj"]; DEV={"f180","acc365","st10","st10sd","xst","tilt","wadj"}
SDS={}
def addnf(d,X):
    m=d["m"][["date","jcd","rno"]].copy(); m["i"]=np.arange(len(m)); x=m.merge(NF,on=["date","jcd","rno"],how="inner")
    A=np.zeros((len(m),6,len(NCOL))); li=x.lane.astype(int).values-1; ii=x.i.values
    for j,c in enumerate(NCOL):
        v=x[c].astype(float)
        if c in DEV: v=v-x.groupby(["date","jcd","rno"])[c].transform("mean")
        if c not in SDS: SDS[c]=float(np.nanstd(v))+1e-9
        A[ii,li,j]=np.nan_to_num(v.values/SDS[c])
    return np.concatenate([X,A],2).astype(np.float32)
WT=pd.read_parquet('/home/claude/-/work/features.parquet',columns=['date','jcd','rno','v_water']).drop_duplicates(['date','jcd','rno'])
def wtype(d): return d["m"][["date","jcd","rno"]].merge(WT,on=["date","jcd","rno"],how="left").v_water.fillna(2).values.astype(int)
A_,B_,C_=[torch.tensor(PERMS[:,k]) for k in range(3)]
PAIR12=torch.tensor(PERMS[:,0]*6+PERMS[:,1]); PAIR23=torch.tensor(PERMS[:,1]*6+PERMS[:,2]); PAIR13=torch.tensor(PERMS[:,0]*6+PERMS[:,2])
WG=torch.tensor(np.array([0,1,2,2,3,3])[PERMS[:,0]])   # 1着の枠のグループ（1,2,3-4,5-6）
class M(torch.nn.Module):
    def __init__(s,k,opt):
        super().__init__(); s.opt=opt; z=lambda *sh: torch.nn.Parameter(torch.zeros(*sh))
        s.a=torch.nn.Parameter(torch.ones(1)); s.W=z(3,k)
        if 'pair' in opt: s.T12=z(36); s.T23=z(36); s.T13=z(36)
        if 'pairw' in opt: s.TW=z(3,36)
        if 'cond' in opt: s.U2=z(4,k); s.U3=z(4,k)
        if 'rel' in opt: s.R2=z(k)
    def forward(s,X,lc,w):
        sc=s.a*lc; h=torch.einsum('nbk,pk->npb',X,s.W)
        sc=sc+h[:,0][:,A_]+h[:,1][:,B_]+h[:,2][:,C_]
        if 'pair' in s.opt: sc=sc+s.T12[PAIR12]+s.T23[PAIR23]+s.T13[PAIR13]
        if 'pairw' in s.opt: sc=sc+s.TW[w][:,PAIR12]
        if 'cond' in s.opt:
            u2=torch.einsum('nbk,gk->ngb',X,s.U2); u3=torch.einsum('nbk,gk->ngb',X,s.U3)
            sc=sc+u2[:,WG,B_]+u3[:,WG,C_]
        if 'rel' in s.opt:   # 2着の強さを1着との差で（1着に近い強さの艇が2着に来やすいか）
            r=X@s.R2; sc=sc-(r[:,B_]-r[:,A_]).abs()*0+ (r[:,B_]*(r[:,A_]>r[:,B_]).float())
        return sc
    def reg(s):
        r=(s.W**2).sum()
        for nm in ('T12','T23','T13','TW','U2','U3','R2'):
            if hasattr(s,nm): r=r+(getattr(s,nm)**2).sum()
        return r
def tfit(X,lc,y,w,opt,l2=1e-3,it=300):
    X=torch.tensor(X); lc=torch.tensor(lc,dtype=torch.float32); y=torch.tensor(y); w=torch.tensor(w)
    m=M(X.shape[2],opt); o=torch.optim.LBFGS(m.parameters(),max_iter=it,history_size=20,line_search_fn='strong_wolfe')
    def cl():
        o.zero_grad(); L=torch.nn.functional.cross_entropy(m(X,lc,w),y)+l2*m.reg(); L.backward(); return L
    o.step(cl); return m
def tpred(m,X,lc,w):
    with torch.no_grad(): return torch.softmax(m(torch.tensor(X),torch.tensor(lc,dtype=torch.float32),torch.tensor(w)),1).numpy().astype(np.float64)
def prep(d,nf):
    X=build(d,['fe','wind','tr'])
    if nf: X=addnf(d,X)
    return X,np.log(np.clip(d["C"],1e-9,1)).astype(np.float32),wtype(d)
def run(V,T,opt,nf,l2=1e-3):
    XV,lV,wV=prep(V,nf); XT,lT,wT=prep(T,nf); ok=V["ok"]&(V["ci"]>=0)
    m=tfit(XV[ok],lV[ok],V["ci"][ok],wV[ok],opt,l2)
    return tpred(m,XV,lV,wV),tpred(m,XT,lT,wT),m
def show(lab,V,T,CV,CT):
    r=ev(V,T,CV,CT,5); r2=ev(V,T,CV,CT,2)
    print(f'{lab:28s} R/日 {r[0]/r[4]:5.1f} 的中 {r[1]/r[0]:.4f} 回収p5 {r[3]/r[2]:.3f} p2 {r2[3]/r2[2]:.3f} LL {ll(T,CT):.4f}',flush=True)
    return r
if __name__=="__main__":
    VARS={'改良形':((),False),'＋3つ(展示等)':((),True),'＋並びの表':(('pair',),True),'＋並び×水面':(('pair','pairw'),True),
          '＋1着別の2,3着モデル':(('cond',),True),'＋並び＋1着別':(('pair','cond'),True),'＋全部':(('pair','pairw','cond'),True)}
    if len(sys.argv)>2: VARS={k:v for k,v in VARS.items() if k in sys.argv[2].split(',')}
    for fo in sys.argv[1].split(','):
        V,T=P[fo]; print('fold',fo,flush=True); show('本番の確率',V,T,V["C"],T["C"])
        for nm,(opt,nf) in VARS.items():
            CV,CT,_=run(V,T,opt,nf); show(nm,V,T,CV,CT)
