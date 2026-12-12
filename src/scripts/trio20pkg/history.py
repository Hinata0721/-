"""State is advanced one completed historical day at a time. Never use race-day K."""
import numpy as np
from .sources import require

class Table:
    """Exponentially weighted means per key. Decay on access, not per row."""
    def __init__(self,half_life,prior):
        self.half=half_life
        self.prior=prior
        self.rows={}
    def get(self,key,day,n):
        row=self.rows.get(key)
        if row is None: return [0.]*n
        d,values,counts=row
        decay=2**((d-day)/self.half)
        return (values*decay/(counts*decay+self.prior)).tolist()
    def add(self,key,day,z):
        nz=np.isfinite(z)
        v=np.where(nz,z,0.)
        if key in self.rows:
            d,w,c=self.rows[key]
            scale=2**((d-day)/self.half)
            self.rows[key]=(day,scale*w+v,scale*c+nz)
        else: self.rows[key]=(day,v,nz.astype(float))

# Only weak shrinkage priors. The latent rating learns from all 15 finishing comparisons.
LANE=np.array([1.55,.15,.00,-.18,-.6,-1.1])
class History:
    def __init__(self):
        self.driver=Table(110,14)
        self.lane=Table(230,12)
        self.motor=Table(21,9)
        self.event=Table(2.3,1.5)
        self.track=Table(170,80)
        self.strength=np.zeros(10000)
        self.last=0
        self.gap_n=np.zeros((3,2,3))
        self.gap_sum=np.zeros_like(self.gap_n)
    def update(self,day,races):
        require(day>self.last,'K dates must increase')
        if self.last: self.strength*=2**(-(day-self.last)/540)
        self.last=day
        cases=[(j,[row['boats'][i] for i in range(1,7)]) for (j,r),row in races.items()
               if len(row['boats'])==6 and sorted(b[2] for b in row['boats'].values())==list(range(1,7))
               and row['distance']==1800]
        if not cases:return
        venue=np.array([v for v,b in cases])
        mat=np.array([b for v,b in cases])
        rid,mot,finish,course,st,t=mat.transpose(2,0,1)
        rid=rid.astype(int);course=course.astype(int)-1
        ability=self.strength[rid]+LANE[course]
        # Compare a racer with the five opponents; update simultaneously after the day.
        prob=1/(1+np.exp(np.clip(ability[:,None,:]-ability[:,:,None],-15,15)))
        surprise=((6-finish)-(prob.sum(2)-.5))/5.
        np.add.at(self.strength,rid,.19*surprise)
        # Margin features: running reference conditioned on finish, course and actual
        # ST contrast of the completed race. No full-period materialized reference.
        order=np.argsort(finish,axis=1)
        ts,cs,ss=[np.take_along_axis(z,order,axis=1)[:,:4] for z in (t,course,st)]
        gaps=np.diff(ts,axis=1)
        good=(gaps>=0)&(gaps<=9)
        idx=(np.broadcast_to(np.arange(3),gaps.shape),(np.diff(cs,axis=1)>0).astype(int),
             np.digitize(np.diff(ss,axis=1),[-.05,.05]))
        g=np.where(good,np.log1p(np.clip(gaps,0,4)),0.)
        expected=(self.gap_sum[idx]+20*.8)/(self.gap_n[idx]+20)
        np.add.at(self.gap_n,idx,good.astype(float));np.add.at(self.gap_sum,idx,g)
        diff=np.where(good,g-expected,0.)
        margin=np.zeros_like(finish);n=np.zeros_like(finish);edge=np.full_like(finish,np.nan)
        ii=np.arange(len(mat))[:,None]
        for sign,start in [(1,0),(-1,1)]:
            lanes=order[:,start:start+3]
            margin[ii,lanes]+=sign*diff
            n[ii,lanes]+=good
            edge[ii[:,0],lanes[:,2]]=np.where(good[:,2],sign*diff[:,2],np.nan)
        margin=np.where(n>0,margin/np.maximum(n,1),np.nan)
        pace=np.full_like(finish,np.nan)
        times=ts[:,:3].mean(axis=1)
        for j in np.unique(venue):
            sel=(venue==j)&np.isfinite(times)
            if sel.sum()>=4:
                pace[sel]=np.where(finish[sel]<=3,(np.median(times[sel])-times[sel,None]).clip(-2,2),np.nan)
        for a,j in enumerate(venue):
            for l in range(6):
                driver=int(rid[a,l]); motor=int(mot[a,l]); pos=finish[a,l]
                tim=st[a,l]-.16
                change=course[a,l]-l
                z=[surprise[a,l],margin[a,l],edge[a,l],pace[a,l],tim]
                self.driver.add(driver,day,z+[abs(tim),change,float(pos==1),float(pos<=3)])
                self.lane.add((driver,l),day,[surprise[a,l],tim,change,float(pos==1),float(pos<=3)])
                self.motor.add((j,motor),day,z[:4])
                self.event.add((j,motor,driver),day,z)
                self.track.add((j,l),day,[float(pos==1),float(pos<=3),tim])
    def row(self,day,site,l,b):
        i=b['toban']; m=b['motor']
        require(self.last<=day-2,'K leakage')
        return ([self.strength[i]]+self.driver.get(i,day,9)+self.lane.get((i,l),day,5)
            +self.motor.get((site,m),day,4)+self.event.get((site,m,i),day,5)+self.track.get((site,l),day,3))

def race_features(history,day,pre,boats):
    site=int(pre['jcd'])
    ex=np.asarray([pre['ex'+i] for i in '123456'])
    lanes=np.arange(1,7)
    course=np.asarray([pre['course'+i] for i in '123456'])
    course_ok=np.array_equal(np.sort(course),lanes)
    if not course_ok: course=lanes
    rows=[]
    for i,b in enumerate(boats):
        l=str(i+1)
        st=pre['st'+l];tilt=pre['tilt'+l];wave=pre['wave']
        loc=b['loc_win'] if b['loc_win']>0 else b['nat_win']
        loc2=b['loc_2'] if b['loc_win']>0 else b['nat_2']
        row=[b['nat_win'],b['nat_2'],loc,loc2,b['loc_win']==0,b['age'],b['weight'],
             {'A1':3,'A2':2,'B1':1,'B2':0}[b['cls']],b['motor_2'] or 33.,b['boat_2'] or 33.,
             b['motor_2']==0,b['boat_2']==0,pre['wind'],wave if np.isfinite(wave) else 3.,
             pre['rno'],ex[i],ex[i]-ex.mean(),ex[i]-ex.min(),(ex<ex[i]).sum(),
             (st if np.isfinite(st) else .12),np.isfinite(st),course[i],course[i]-i-1,course_ok,
             tilt if np.isfinite(tilt) else 0.,np.isfinite(tilt)]
        rows.append(row+history.row(day,site,i,b))
    z=np.array(rows,dtype='f')
    rel=z[:,[0,1,2,3,5,6,7,8,9,19,26,27,28,30,31,36,41,45]]
    relative=rel-rel.mean(0)
    lane=np.eye(6,dtype='f')*2.5
    venue=np.broadcast_to(np.eye(24,dtype='f')[site-1],(6,24))
    return np.column_stack([z,relative,lane,venue]),[b['toban'] for b in boats]
