# 1か月ずつずらす採点（2026-12-08、ユーザー「そこをなんとかできないのか」）。
# 本番のモデル（2022-01〜2025-06で学習）はそのまま。混ぜた形の補正（連鎖・改良形）だけを、その月の前の期間で学び直し、その月を予想する。
# 線は 2025年7〜12月で決めた 0.7432（2026年は使っていない）。金額は5乗。どの月も、その月より前のデータしか使わない
import numpy as np, pandas as pd, pickle, sys
exec(open('mx1.py').read().split('\nif __name__')[0])
V,T=P['main']
D={k:(np.concatenate([V[k],T[k]]) if isinstance(V[k],np.ndarray) else V[k]) for k in V}; D["m"]=pd.concat([V["m"],T["m"]],ignore_index=True)
dd=pd.to_datetime(D["m"].date)
def subd(msk):
    o=sub(D,msk,1.0); o["days"]=float(pd.Series(o["m"].date[o["ok"]]).nunique()); return o
mode=sys.argv[1]   # '3' '6' 'all' 'q6'
out={}
if mode=='q6': plan=[(s,pd.Timestamp(s)+pd.DateOffset(months=3)) for s in ('2026-01-01','2026-04-01','2026-07-01','2026-10-01')]
else: plan=[(f'2026-{m:02d}-01',pd.Timestamp(f'2026-{m:02d}-01')+pd.DateOffset(months=1)) for m in range(1,11)]
for t0,t1 in plan:
    t0=pd.Timestamp(t0); k=6 if mode=='q6' else (None if mode=='all' else int(mode))
    s0=pd.Timestamp('2025-07-01') if k is None else max(pd.Timestamp('2025-07-01'),t0-pd.DateOffset(months=k))
    tr=((dd>=s0)&(dd<t0)).values; te=((dd>=t0)&(dd<t1)&(dd<='2026-10-18')).values
    o=comps(subd(tr),subd(te)); MB=0.65*o['CH']+0.35*o['R3']
    out[str(t0.date())]=dict(te=np.where(te)[0],MB=MB.astype(np.float32))
    print(mode,t0.date(),'train',s0.date(),'rows',tr.sum(),te.sum(),flush=True)
pickle.dump(out,open(f'/tmp/eq/wf_{mode}.pkl','wb'))
