import numpy as np
from model import prepare,stage,predict,grouped
x=np.broadcast_to(np.array([5.,35.,5.,35.,33.,33.,40.,53.,.5]),(2,6,9)).astype(np.float32).copy()
y=np.array([[20251231,1,1],[20251231,1,2]],dtype=int)
pre=prepare(x,y[:,1],y[:,2])
w=[]
for a in ([],[0],[0,1]):
 d=stage(pre,a);w.append(np.zeros(d[0].shape[1]+sum(d[2])))
p=predict(x,y,w)
np.testing.assert_allclose(p,1/120)
g=grouped(p[0]);assert [len(v) for v in g.values()]==[3,5,5]
assert len(set(sum(g.values(),[])))==13
# Directly activate a conditional frame coefficient and check order of alternatives reverses.
offset=stage(pre,[0])[0].shape[1]+6+144+18
w[1][offset+0*6+2]=3
w[1][offset+1*6+3]=3
p=predict(x,y,w)
from model import TRI
for a,b,c in ((0,2,3),(1,3,2)):
 assert p[0,(TRI[:,0]==a)&(TRI[:,1]==b)].sum()>p[0,(TRI[:,0]==a)&(TRI[:,1]==c)].sum()
print('PASS: all 120 probabilities + 3/5/5 + winner-conditioned rank reversal')
