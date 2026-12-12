"""A joint set/order model. All arrays use the lexicographic 20 sets x 6 orders layout."""
import itertools
import numpy as np
from scipy.special import expit, logsumexp
from scipy.optimize import minimize

SETS=list(itertools.combinations(range(6),3))
ORDERS=[list(itertools.permutations(s)) for s in SETS]
LABEL=np.array(['-'.join(str(i+1) for i in t) for group in ORDERS for t in group])
LOOKUP={s:i for i,s in enumerate(LABEL)}
# Map shared node and pair energies to logits. This is fixed combinatorics, not fitted priors.
RANK=4
C=3+8*RANK
A=np.zeros((6*3+4*36,20+120),np.float32)
def edge(r,i,j): return 18+36*r+6*i+j
for n,group in enumerate(ORDERS):
    for i in SETS[n]: A[3*i,n]=1
    for i,j in itertools.permutations(SETS[n],2): A[edge(0,i,j),n]=.5
    for pos,(i,j,k) in enumerate(group):
        c=20+6*n+pos
        A[3*i+1,c]=A[3*j+2,c]=1
        for r,(l,h) in enumerate([(i,j),(i,k),(j,k)],1): A[edge(r,l,h),c]=1

def init(dim,count,seed,width=64):
    rng=np.random.default_rng(seed)
    def noise(n,d,scale): return rng.normal(0,scale,(n,d)).astype('f')
    return dict(E=noise(count+1,8,.02), W=noise(dim+8,width,1/(dim+8)**.5),
        b=np.zeros(width,'f'),M=noise(width*4,width,.30/width**.5),c=np.zeros(width,'f'),
        O=noise(width,C,.30/width**.5),bias=np.zeros(140,'f'))

def forward(weights,x,ids,rng=None):
    n=len(x)
    emb=weights['E'][ids]*(ids>0)[...,None]
    keep=(rng.random(ids.shape+(1,))>.20).astype('f')/.8 if rng is not None else np.ones(ids.shape+(1,),'f')
    emb=emb*keep
    full=np.concatenate((x,emb),axis=2).reshape(n*6,-1)
    u=full@weights['W']+weights['b']
    a=expit(u)
    h=(u*a).reshape(n,6,-1)
    # Adjacent lanes and field context, without wrapping lane six to lane one.
    pad=np.zeros_like(h[:,:1])
    left=np.concatenate((pad,h[:,:5]),axis=1)
    right=np.concatenate((h[:,1:],pad),axis=1)
    ctx=np.concatenate((h,left,right,np.broadcast_to(h.mean(1,keepdims=True),h.shape)),axis=2).reshape(n*6,-1)
    v=ctx@weights['M']+weights['c']
    b=expit(v)
    res=h.reshape(n*6,-1)+v*b
    drop=(rng.random(res.shape)>.12).astype('f')/.88 if rng is not None else 1.
    res=res*drop
    out=(res@weights['O']).reshape(n,6,C)
    uv=out[:,:,3:].reshape(n,6,2,4,RANK).transpose(2,0,3,1,4)
    l,r=uv
    e=(l@r.swapaxes(-1,-2))/np.float32(RANK**.5)
    z=np.concatenate([out[:,:,:3].reshape(n,18),e.reshape(n,-1)],axis=1)@A+weights['bias']
    return z,(ids,full,u,a,h,ctx,v,b,res,drop,l,r,keep)

def backward(w,cache,d):
    ids,full,u,a,h,ctx,v,b,res,drop,l,r,keep=cache
    n=len(ids)
    g={'bias':d.sum(0)}
    f=d@A.T
    de=f[:,18:].reshape(n,4,6,6)/np.float32(RANK**.5)
    duv=np.stack([de@r,de.swapaxes(-1,-2)@l],axis=0)
    do=np.concatenate([f[:,:18].reshape(n,6,3),duv.transpose(1,3,0,2,4).reshape(n,6,-1)],2).reshape(n*6,C)
    g['O']=res.T@do
    dh=(do@w['O'].T)*drop
    dv=dh*(b+v*b*(1-b))
    g['M']=ctx.T@dv
    g['c']=dv.sum(0)
    me,left,right,mean=np.split((dv@w['M'].T).reshape(n,6,-1),4,axis=2)
    dh=dh.reshape(h.shape)+me+mean.mean(1,keepdims=True)
    dh[:,:5]+=left[:,1:]
    dh[:,1:]+=right[:,:5]
    du=dh.reshape(u.shape)*(a+u*a*(1-a))
    g['W']=full.T@du
    g['b']=du.sum(0)
    g['E']=np.zeros_like(w['E'])
    np.add.at(g['E'],ids.ravel(),(du@w['W'][-8:].T)*keep.reshape(-1,1))
    g['E'][0]=0
    return g

def loss(z,y):
    # -log P(set) -log P(order|set). Only the observed set supplies order gradients.
    n=len(y); i=np.arange(n); s=y//6; j=y%6
    ls=z[:,:20]; lo=z[:,20:].reshape(n,20,6)[i,s]
    ls=ls-logsumexp(ls,1,keepdims=True)
    lo=lo-logsumexp(lo,1,keepdims=True)
    d=np.zeros_like(z)
    d[:,:20]=np.exp(ls)
    d[i,s]-=1
    d[:,20:].reshape(n,20,6)[i,s]=np.exp(lo)
    d[i,20+y]-=1
    return -(ls[i,s]+lo[i,j]).mean(),d/n

def predict(w,x,ids):
    return np.concatenate([forward(w,x[i:i+1024],ids[i:i+1024])[0] for i in range(0,len(x),1024)])

def train(x,ids,y,valid,seed,epochs=22,batch=512):
    rng=np.random.default_rng(seed)
    w=init(x.shape[2],int(ids.max()),seed)
    first={k:np.zeros_like(v) for k,v in w.items()}
    second={k:np.zeros_like(v) for k,v in w.items()}
    best=None; val=np.inf; steps=0; history=[]
    for epoch in range(epochs):
        perm=rng.permutation(len(y))
        lr=.00035+.0027*(1+np.cos(np.pi*epoch/epochs))*.5
        for i in range(0,len(y),batch):
            rows=perm[i:i+batch]
            logits,cache=forward(w,x[rows],ids[rows],rng)
            _,d=loss(logits,y[rows])
            g=backward(w,cache,d)
            steps+=1
            for k in w:
                if k=='E': g[k]+=1e-4*w[k]
                first[k]*=.9; first[k]+=.1*g[k]
                second[k]*=.999; second[k]+=.001*g[k]**2
                w[k]*=1-lr*.015
                w[k]-=(lr/(1-.9**steps))*first[k]/(np.sqrt(second[k]/(1-.999**steps))+1e-7)
            w['E'][0]=0
        vx,vi,vy=valid
        current=float(loss(predict(w,vx,vi),vy)[0])
        history.append(current)
        print('seed',seed,'epoch',epoch+1,'validation NLL',round(current,6),flush=True)
        if current<val:
            val=current; best={k:v.copy() for k,v in w.items()}; best_epoch=epoch
        if best is None: raise FloatingPointError('non-finite loss')
        if epoch-best_epoch>=5: break
    return best,history

def calibrate(z,y):
    # Fit two inverse temperatures on September 2025. No model selection on 2026.
    s=y//6
    def solve(a,t):
        a=a.astype(float)
        def fun(k): return (logsumexp(k[0]*a,1)-k[0]*a[np.arange(len(t)),t]).mean()+.015*(k[0]-1)**2
        r=minimize(fun,[1.],bounds=[(.7,1.35)],method='L-BFGS-B')
        if not np.isfinite(r.fun): raise ValueError(r.message)
        return float(r.x[0])
    return [solve(z[:,:20],s),solve(z[:,20:].reshape(-1,20,6)[np.arange(len(y)),s],y%6)]

def probabilities(z,scale):
    a=z[:,:20].astype(float)*scale[0]
    b=z[:,20:].astype(float).reshape(-1,20,6)*scale[1]
    joint=(a-logsumexp(a,1,keepdims=True))[:,:,None]+b-logsumexp(b,2,keepdims=True)
    return np.exp(joint.reshape(-1,120))
