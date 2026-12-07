# 確認：本番と同じ計算（chain_v1.py：前日までの成績から特徴を作る）で出した確率が、学習の計算と一致するか（2026-11-28〜30）
import sys, json, numpy as np, pandas as pd, itertools, os
os.environ["YOSO_ROOT"]="/tmp/chk"; os.makedirs("/tmp/chk/work",exist_ok=True)
import shutil; shutil.copy('/tmp/chain_v1.json','/tmp/chk/work/chain_v1.json'); shutil.copy('/home/claude/-/work/rec_v3.json','/tmp/chk/work/rec_v3.json')
sys.path.insert(0,'/home/claude/-/src/scripts'); import chain_v1 as CH, rec_v3 as R3
PERMS=np.array(list(itertools.permutations(range(6),3)))
R='/home/claude/-/work/'
kb=pd.read_parquet(R+'k_boats.parquet'); kb["date"]=pd.to_datetime(kb.date)
bb=pd.read_parquet(R+'b_boats.parquet'); bb["date"]=pd.to_datetime(bb.date)
F=pd.read_parquet(R+'features.parquet'); F["date"]=pd.to_datetime(F.date)
PV=pd.read_parquet('/tmp/prev.parquet')
CD=np.load('/tmp/chain_v1_CD.npy'); M=pd.read_parquet('/tmp/chain_v1_m.parquet'); M["i"]=np.arange(len(M))
exec(open('lib.py').read()); V,T=P['main']; C0=np.concatenate([V["C"],T["C"]])
diffs=[]; tops=[]; go=[]
for day in pd.to_datetime(["2026-11-28","2026-11-29","2026-11-30"]):
    kh=kb[kb.date<day]; bt=bb[bb.date==day]
    pv=PV[PV.date==day]
    bi={}
    for (j,r),g in pv.groupby(["jcd","rno"]):
        bi[(int(j),int(r))]=dict(boats={int(l):dict(ex_time=(None if pd.isna(x) else float(x)),tilt=(None if pd.isna(t) else float(t))) for l,x,t in zip(g.lane,g.xt,g.tilt)},
                              st={int(l):dict(course=(None if pd.isna(c) else int(c)),st=(None if pd.isna(s) else float(s))) for l,c,s in zip(g.lane,g.xc,g.xst)})
    tr=R3.trend(kh,day,bt,bi); hs=CH.hist(kh,day,pd.to_numeric(bt.toban,errors='coerce').dropna().astype(int).unique().tolist())
    mm=M[M.date==day]
    for _,x in mm.iterrows():
        j,r=int(x.jcd),int(x.rno); f=F[(F.date==day)&(F.jcd==j)&(F.rno==r)]
        if len(f)!=6: continue
        rows={int(l):row for l,row in zip(f.lane,f.to_dict('records'))}
        b=bt[(bt.jcd==j)&(bt.rno==r)]; tob={int(l):int(t) for l,t in zip(b.lane,pd.to_numeric(b.toban,errors='coerce')) if pd.notna(t)}
        ex=CH.boat_extra(bi.get((j,r)),tob,hs)
        p=CH.probs(C0[x.i],rows,x.wind,tr,ex,j,r,PERMS); q=CD[x.i].astype(float)
        diffs.append(np.abs(p-q).sum()/2); tops.append(len(set(np.argsort(-p)[:13])&set(np.argsort(-q)[:13]))/13)
        thr=json.load(open('/tmp/chain_v1.json'))["thr"]["13"]
        go.append((np.sort(p)[::-1][:13].sum()>=thr)==(np.sort(q)[::-1][:13].sum()>=thr))
print(f'レース {len(diffs)}  確率のずれ（全変動距離）平均 {np.mean(diffs):.4f} 最大 {np.max(diffs):.4f}  上位13点の一致 {np.mean(tops):.3f}  買う・見送りの一致 {np.mean(go):.3f}')
