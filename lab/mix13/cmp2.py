# 期間ごと：2025下期の前半・後半（互いに当てはめた予想。本番の確率はこの期間を学習に使っていない）と2025上期（参考：本番の確率はこの期間を学習に使っている）
import numpy as np, pandas as pd, pickle
exec(open('mx1.py').read().split('\nif __name__')[0])
S,TM,h=pickle.load(open('/tmp/mx1.pkl','rb')); V,T=P['main']
WC=0.65; S['MIX']=WC*S['CH']+(1-WC)*S['R3']
def ev(d,C,a,thr,msk=None):
    t=np.argsort(-C,1)[:,:13]; p=np.take_along_axis(C,t,1); wind=d["m"].wind.fillna(0).values
    s=d["ok"]&(p.sum(1)>=thr)&(wind<=4)
    if msk is not None: s&=msk
    w=p**a; w/=w.sum(1,keepdims=True); amt=np.maximum(100,np.round(3600*w/100)*100); hm=t==d["ci"][:,None]
    ret=np.where(hm,amt,0).sum(1)/100*d["m"].tri_pay.fillna(0).values
    return s.sum(),hm.any(1)[s].mean(),ret[s].sum()/amt.sum(1)[s].sum(),(ret[s].sum()-amt.sum(1)[s].sum())/1e4
def th18(C,ok,days): return np.sort(np.sort(C,1)[:,::-1][:,:13].sum(1)[ok])[::-1][int(18*days)]
ms=[h,~h]; nm=['2025年7〜9月','2025年10〜12月']
for i in (0,1):
    tr,te=ms[1-i],ms[i]; dte=V["days"]*te.mean(); dtr=V["days"]*tr.mean()
    a=ev(V,V["C"],2,0.725745,te); tb=th18(S['MIX'][tr],V["ok"][tr],dtr); b=ev(V,S['MIX'],5,tb,te)
    print(f"{nm[i]} 本番 {a[0]/dte:.1f}R/日 的中{a[1]*100:.1f}% 回収{a[2]*100:.1f}% {a[3]:+.1f}万 / 混ぜた形 {b[0]/dte:.1f}R/日 的中{b[1]*100:.1f}% 回収{b[2]*100:.1f}% {b[3]:+.1f}万",flush=True)
VA,TA=P['A']; o=comps(VA,TA); MA=WC*o['CH']+(1-WC)*o['R3']
for thrp,thrm,lab in ((0.764354,None,'基準はその期間の前で決めた値'),(0.725745,0.743196,'基準は今の値')):
    if thrm is None:
        # 混ぜた形の基準：本番と同じ日あたりのレース数の割合（18/20.76）に合わせる
        a=ev(TA,TA["C"],2,thrp); n=int(a[0]*18/20.76); c=np.sort(np.sort(MA,1)[:,::-1][:,:13].sum(1)[TA["ok"]&(TA["m"].wind.fillna(0).values<=4)])[::-1]; thrm=c[n]
    a=ev(TA,TA["C"],2,thrp); b=ev(TA,MA,5,thrm)
    print(f"2025年1〜6月（{lab}） 本番 {a[0]/TA['days']:.1f}R/日 的中{a[1]*100:.1f}% 回収{a[2]*100:.1f}% {a[3]:+.1f}万 / 混ぜた形 {b[0]/TA['days']:.1f}R/日 的中{b[1]*100:.1f}% 回収{b[2]*100:.1f}% {b[3]:+.1f}万",flush=True)
