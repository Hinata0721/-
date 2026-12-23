"""Offline six-boat conditional softmax. Train from pre-race B only; K is labels."""
import numpy as np
from itertools import permutations
from scipy.optimize import minimize

TRI=np.asarray(list(permutations(range(6),3)),dtype=np.int8)
LOOK={tuple(x):i for i,x in enumerate(TRI.tolist())}
LANE=np.arange(6,dtype=np.int32)
# Scale units around ordinary values to keep optimization well-conditioned.
CENTER=np.array([5.,35.,5.,35.,33.,33.,40.,53.,.5],dtype=np.float32)
SCALE=np.array([1.6,18.,1.8,20.,12.,12.,11.,4.,.4],dtype=np.float32)

def prepare(x,j,jrace):
    miss=x[:,:,:6]==0
    x=np.clip((x-CENTER)/SCALE,-3,3)
    x[:,:,:6][miss]=0
    n=len(x)
    lane=np.broadcast_to(LANE[None,:],(n,6))
    j=np.asarray(j,dtype=np.int32)
    if np.any((j<1)|(j>24)):raise ValueError('invalid venue')
    num=[x, x-x.mean(axis=1,keepdims=True),miss.astype(np.float32),
         x[:,:,:1]**2, x[:,:,0:1]*x[:,:,4:5],
         np.maximum.accumulate(x[:,:,0],axis=1)[:,:,None]-x[:,:,0:1],
         x[:,:,0:1]*(lane[:,:,None]==0),x[:,:,4:5]*(lane[:,:,None]==0),
         x[:,:,0:1]*(lane[:,:,None]>=3)]
    cats=[lane,(j[:,None]-1)*6+lane,((np.asarray(jrace)-1)//4).astype(np.int32)[:,None]*6+lane]
    return x,np.ascontiguousarray(np.concatenate(num,axis=2),dtype=np.float32),cats

def stage(pre, previous):
    x,numeric,cats=pre
    r=len(x)
    source=np.arange(r)
    boat=np.broadcast_to(LANE[None,:],(r,6))
    logits_codes=list(cats)
    lengths=[6,144,18]
    keep=np.ones((r,6),dtype=bool)
    extras=[]
    for k,a in enumerate(previous):
        a=np.broadcast_to(np.asarray(a,dtype=int),(r,))
        keep[source,a]=False
        diff=boat-a[:,None]
        first_nat=x[source,a,0:1]
        first_motor=x[source,a,4:5]
        mask_out=(diff>0).astype(np.float32)
        extras.extend((x[:,:,0:1]*first_nat[:,None,:],x[:,:,4:5]*first_motor[:,None,:],
                      mask_out[:,:,None]*first_nat[:,None,:],
                      (np.abs(diff)==1)[:,:,None]*x[:,:,4:5]))
        logits_codes.append(a[:,None]*6+boat);lengths.append(36)
    if len(previous)==2:
        first=np.broadcast_to(np.asarray(previous[0],dtype=np.int32),(r,))
        second=np.broadcast_to(np.asarray(previous[1],dtype=np.int32),(r,))
        logits_codes.append((first*6+second)[:,None]*6+boat);lengths.append(216)
    a=np.ascontiguousarray(np.concatenate([numeric,*extras],axis=2),dtype=np.float32) if extras else numeric
    return a.reshape(r*6,-1), [b.astype(np.int32,copy=False).ravel() for b in logits_codes], lengths, keep

def logits(design,w):
    a,c,l,keep=design
    v=a@w[:a.shape[1]].astype(np.float32)
    p=a.shape[1]
    for idx,n in zip(c,l):
        v+=w[p:p+n].astype(np.float32)[idx];p+=n
    return v.reshape(keep.shape)

def soft(v,keep):
    q=np.where(keep,v,-1e9).astype(np.float64)
    q=np.exp(q-q.max(axis=1,keepdims=True));return q/q.sum(axis=1,keepdims=True)

def fit(x,y,penalty=4e-5,maxiter=95,decay=1.):
    # Optimization is a grouped softmax (not six independent binary labels).
    n=len(y);pre=prepare(x,y[:,1],y[:,2]);weights=[]
    year=y[:,0]//10000;month=y[:,0]//100%100;stamp=year+(month-1)/12
    mix=decay**(stamp.max()-stamp);mix=mix/mix.sum()
    for pos in range(3):
        design=stage(pre,[y[:,3+k] for k in range(pos)])
        a,c,l,keep=design;label=y[:,3+pos]
        if not keep[np.arange(n),label].all(): raise ValueError('duplicate finish')
        def objective(w):
            p=soft(logits(design,w),keep)
            q=p[np.arange(n),label]
            loss=-np.dot(np.log(np.maximum(q,1e-20)),mix)+penalty*np.dot(w,w)/2
            p[np.arange(n),label]-=1
            e=(p*mix[:,None]).ravel()
            grad=[(a.T@e.astype(np.float32)).astype(np.float64)]
            grad.extend(np.bincount(i,weights=e,minlength=L) for i,L in zip(c,l))
            return loss,np.concatenate(grad)+penalty*w
        fit=minimize(objective,np.zeros(a.shape[1]+sum(l)),jac=True,method='L-BFGS-B',
                     options={'maxiter':maxiter,'ftol':2e-8,'gtol':8e-6})
        if not np.isfinite(fit.fun):raise ValueError('nonfinite fit')
        print(f'rank {pos+1}: loss={fit.fun:.5f}, iterations={fit.nit}, converged={fit.success}',flush=True)
        weights.append(fit.x.tolist())
    return weights

def predict(x,y,w):
    pre=prepare(x,y[:,1],y[:,2]);n=len(y)
    first=soft(logits(stage(pre,[]),np.array(w[0])),np.ones((n,6),bool))
    out=np.empty((n,120))
    for a in range(6):
        design=stage(pre,[a]);second=soft(logits(design,np.array(w[1])),design[-1])
        for b in range(6):
            if a==b:continue
            design=stage(pre,[a,b]);third=soft(logits(design,np.array(w[2])),design[-1])
            idx=[i for i,t in enumerate(TRI) if t[0]==a and t[1]==b]
            out[:,idx]=first[:,a,None]*second[:,b,None]*third[:,TRI[idx,2]]
    if not np.allclose(out.sum(axis=1),1,atol=1e-10):raise ValueError('not normalized')
    return out

def grouped(p):
    items=np.argsort(-p,kind='stable')[:13].tolist()
    return {k:['-'.join(str(int(a)+1) for a in TRI[i]) for i in ids]
            for k,ids in [('honmei',items[:3]),('osae',items[3:8]),('ana',items[8:13])]}
