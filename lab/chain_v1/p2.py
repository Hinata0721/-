# まだ使っていない競艇の情報（すべてレース前に分かるもの）を艇ごとに作る
import numpy as np, pandas as pd
R='/home/claude/-/work/'
k=pd.read_parquet(R+'k_boats.parquet'); b=pd.read_parquet(R+'b_boats.parquet')
k["date"]=pd.to_datetime(k.date); b["date"]=pd.to_datetime(b.date)
k["isF"]=(k.finish_raw=="F").astype(int); k["isAcc"]=k.finish_raw.str.match(r"^(F|L|S)").astype(int)
# 日ごとの累計（その日の結果は次の日から使う）
dd=k.groupby(["toban","date"]).agg(nF=("isF","sum"),nA=("isAcc","sum"),n=("isF","size")).reset_index().sort_values(["toban","date"])
for c in ("nF","nA","n"): dd["c_"+c]=dd.groupby("toban")[c].cumsum()
q=b[["date","jcd","rno","lane","toban","cls"]].copy().sort_values("date")
def asof(q,dd,cols,shift_days,suffix):
    x=q[["date","toban"]].drop_duplicates().copy(); x["d2"]=x.date-pd.Timedelta(days=shift_days)
    y=dd[["toban","date"]+cols].rename(columns={"date":"d2"}).sort_values("d2")
    x=pd.merge_asof(x.sort_values("d2"),y,on="d2",by="toban",direction="backward",allow_exact_matches=(shift_days>0))
    return x[["date","toban"]+cols].rename(columns={c:c+suffix for c in cols})
cols=["c_nF","c_nA","c_n"]
now=asof(q,dd,cols,0,"_0"); past=asof(q,dd,cols,180,"_180"); past365=asof(q,dd,cols,365,"_365")
q=q.merge(now,on=["date","toban"],how="left").merge(past,on=["date","toban"],how="left").merge(past365,on=["date","toban"],how="left")
for c in cols:
    for s in ("_0","_180","_365"): q[c+s]=q[c+s].fillna(0)
q["f180"]=q.c_nF_0-q.c_nF_180; q["acc365"]=(q.c_nA_0-q.c_nA_365)/(q.c_n_0-q.c_n_365+20)
# 直近10走のST（平均とばらつき）
ks=k[k.st_race.notna()].sort_values(["toban","date","rno"]).copy()
g=ks.groupby("toban").st_race
ks["st10"]=g.transform(lambda s:s.rolling(10,min_periods=3).mean()); ks["st10sd"]=g.transform(lambda s:s.rolling(10,min_periods=3).std())
last=ks.groupby(["toban","date"])[["st10","st10sd"]].last().reset_index().sort_values("date")
q=pd.merge_asof(q.sort_values("date"),last,on="date",by="toban",direction="backward",allow_exact_matches=False)
# 休み明けの日数・その日の何回目の乗艇か
rd=k[["toban","date"]].drop_duplicates().sort_values("date")
rd["prev"]=rd.groupby("toban").date.shift(1)
q=pd.merge_asof(q.sort_values("date"),rd.rename(columns={"date":"d_last"}).assign(date=lambda x:x.d_last)[["date","toban","d_last"]],on="date",by="toban",direction="backward",allow_exact_matches=False)
q["rest"]=((q.date-q.d_last).dt.days).clip(1,60).fillna(60)
q["ride"]=q.groupby(["date","toban"]).rno.rank(method="first")-1
# 級別の上がり下がり（約半年前との差）
cn={"A1":4,"A2":3,"B1":2,"B2":1}; q["cls_n"]=q.cls.map(cn)
cb=b[["date","toban","cls"]].assign(cls_old=lambda x:x.cls.map(cn)).drop(columns="cls").drop_duplicates(["toban","date"]).rename(columns={"date":"d2"}).sort_values("d2")
x=q[["date","toban"]].drop_duplicates().assign(d2=lambda x:x.date-pd.Timedelta(days=200)).sort_values("d2")
x=pd.merge_asof(x,cb,on="d2",by="toban",direction="backward")[["date","toban","cls_old"]]
q=q.merge(x,on=["date","toban"],how="left"); q["cls_chg"]=(q.cls_n-q.cls_old).fillna(0)
# 体重の変化（前のレースの番組表との差）
bw=b[["date","toban","weight"]].dropna().drop_duplicates(["toban","date"]).sort_values("date")
q=pd.merge_asof(q.sort_values("date"),bw.rename(columns={"weight":"w_prev"}),on="date",by="toban",direction="backward",allow_exact_matches=False)
q=q.merge(b[["date","jcd","rno","lane","weight"]],on=["date","jcd","rno","lane"],how="left"); q["w_chg"]=(q.weight-q.w_prev).clip(-5,5).fillna(0)
out=q[["date","jcd","rno","lane","f180","acc365","st10","st10sd","rest","ride","cls_chg","w_chg"]]
out.to_parquet('/tmp/newf3.parquet'); print(out.describe().T.round(3))
