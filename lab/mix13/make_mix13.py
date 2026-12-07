# 連鎖(chain_v1) 0.65 ＋ 改良形(rec_v3) 0.35 の確率平均（割合は 2025H2 の「反対側で学んだ予想」の当てはまりで決めた。2026は見ていない）
# 本番の記録用の基準 thr：今の連鎖・改良形と同じく、2026年1〜11月で1日18Rになる値（両方とも 2025-07〜2026-11 で学んだ本番の重みの確率）
import numpy as np, pandas as pd, json
exec(open('train_chain.py').read().split("V,T=P['main']")[0])
WC=0.65
V,T=P['main']; D=cat(V,T); M=pd.read_parquet('/tmp/chain_v1_m.parquet')
assert (M[["jcd","rno"]].values==D["m"][["jcd","rno"]].values).all()
CD=np.load('/tmp/chain_v1_CD.npy').astype(float)
J=json.load(open('/home/claude/-/work/rec_v3.json')); w=np.array(J["w"],float); k=int(J["k"])
X=feats(D,{})[:,:,:k].astype(float); lD=np.log(np.clip(D["C"],1e-9,1))
OH=[np.eye(6)[PERMS[:,q]] for q in range(3)]
s=w[-1]*lD
for q in range(3): s=s+(X@w[q*k:(q+1)*k])@OH[q].T
s-=s.max(1,keepdims=True); RD=np.exp(s); RD/=RD.sum(1,keepdims=True)
isT=(D["m"].date>='2026-01-01').values; okT=D["ok"]&isT
c=np.sort(RD,1)[:,::-1][:,:13].sum(1); print('rec_v3 thr 再現',float(np.sort(c[okT])[::-1][int(18*T["days"])]),'json',J["thr"])
MD=WC*CD+(1-WC)*RD
c=np.sort(MD,1)[:,::-1][:,:13].sum(1); thr=float(np.sort(c[okT])[::-1][int(18*T["days"])])
print('mix13 thr',thr)
np.save('/tmp/mix13_RD.npy',RD.astype(np.float32)); np.save('/tmp/mix13_MD.npy',MD.astype(np.float32))
json.dump(dict(version="mix13_v1",note="2026-12-08 並行記録（表示・購入に使わない）。連鎖モデル(chain_v1)と改良形(rec_v3)の確率を w_chain : 1-w_chain で平均。src/scripts/mix13.py",
  w_chain=WC,N=13,thr=thr,power=5,budget=3600,max_wind=4,
  weight_from="2025-07〜12 を7〜9月・10〜12月に分け、反対側で学んだ連鎖・改良形の確率で対数尤度が最大になる割合（0.65）。2026年は使っていない",
  thr_from="本番の重み（2025-07〜2026-11で学習）の確率で、2026年1〜11月に1日18Rになる値（連鎖・改良形と同じ決め方）"),
  open('/tmp/mix13.json','w'),ensure_ascii=False,indent=1)
