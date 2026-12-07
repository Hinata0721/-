# 入れ替え前の徹底比較：今の本番（本番の形・13点・確率の2乗・基準0.725745）と 混ぜた形13点（連鎖0.65＋改良形0.35・p^5）
# 2026-01-01〜10-18（学習・選定に使っていない期間。1回だけ採点）
import numpy as np, pandas as pd, pickle, json
exec(open('mx2.py').read().split('\nif __name__')[0])
WC=0.65; S['MIX']=WC*S['CH']+(1-WC)*S['R3']; TM['MIX']=WC*TM['CH']+(1-WC)*TM['R3']
m=T["m"].copy(); wind=m.wind.fillna(0).values.astype(float); pay=m.tri_pay.fillna(0).values
br=pd.read_parquet('/home/claude/-/work/b_races.parquet',columns=['date','jcd','rno','deadline','b_race_name'])
br['date']=pd.to_datetime(br.date); m['date_']=pd.to_datetime(m.date)
mm=m[['date_','jcd','rno']].astype({'jcd':int,'rno':int}).merge(br.astype({'jcd':int,'rno':int}),left_on=['date_','jcd','rno'],right_on=['date','jcd','rno'],how='left')
hr=mm.deadline.fillna('').str.slice(0,2).apply(lambda s:int(s) if s.isdigit() else -1).values
tod=np.where(hr<0,'不明',np.where(hr<12,'朝（〜12時）',np.where(hr<17,'昼（12〜17時）','夜（17時〜）')))
VS=json.load(open('/home/claude/-/work/venue_static.json')); water=np.array([VS[str(int(j))]['water'] for j in m.jcd.values])
grade=np.where(mm.b_race_name.fillna('').str.contains('一般'),'一般','一般以外')
first=np.array([int(p[0]) for p in PERMS]) if 'PERMS' in dir() else None
P1=TM['C'][:,first==0].sum(1)
def thrS(nm,K=13,per=18):
    CF=S[nm]; return np.sort(np.sort(CF,1)[:,::-1][:,:K].sum(1)[V["ok"]])[::-1][int(per*V["days"])]
def form(nm,a,thr):
    CE=TM[nm]; t=np.argsort(-CE,1)[:,:13]; p=np.take_along_axis(CE,t,1)
    s=T["ok"]&(p.sum(1)>=thr)&(wind<=4)
    w=p**a; w/=w.sum(1,keepdims=True); amt=np.maximum(100,np.round(3600*w/100)*100); hm=t==T["ci"][:,None]
    ret=np.where(hm,amt,0).sum(1)/100*pay
    return dict(s=s,inv=amt.sum(1),ret=ret,hit=hm.any(1),t=t,amt=amt,conf=p.sum(1),thr=thr)
F={}
F['本番']=form('C',2,0.725745)
F['混ぜた形']=form('MIX',5,thrS('MIX'))
F['本番・p5']=form('C',5,0.725745)
F['本番・18R基準']=form('C',2,thrS('C'))
F['本番・18R基準・p5']=form('C',5,thrS('C'))
F['混ぜた形・p2']=form('MIX',2,thrS('MIX'))
F['連鎖のみ']=form('CH',5,thrS('CH'))
F['改良形のみ']=form('R3',5,thrS('R3'))
days=pd.to_datetime(m.date).values; ud=np.unique(days[T["ok"]]); di=np.searchsorted(ud,days)
order=np.lexsort((m.rno.values.astype(int),m.jcd.values.astype(int),days))
def summ(f,msk=None):
    s=f['s'] if msk is None else f['s']&msk; n=s.sum()
    if n==0: return dict(n=0)
    inv=f['inv'][s].sum(); ret=f['ret'][s].sum()
    return dict(n=int(n),Rd=n/T['days'],hit=f['hit'][s].mean(),roi=ret/inv,pl=(ret-inv)/1e4)
def risk(f):
    s=f['s']; o=order[s[order]]; pl=(f['ret']-f['inv'])[o]; cum=np.cumsum(pl); dd=(np.maximum.accumulate(np.r_[0,cum])[1:]-cum).max()
    h=f['hit'][o]; ms=c=0
    for x in h: c=0 if x else c+1; ms=max(ms,c)
    dy=pd.Series(pl).groupby(days[o]).sum(); neg=(dy<0).values; ln=c=0
    for x in neg: c=c+1 if x else 0; ln=max(ln,c)
    mon=pd.Series(pl).groupby(pd.to_datetime(days[o]).month).sum()
    mx=f['amt'].max(1)[s]
    return dict(dd=dd/1e4,miss=ms,negrun=ln,plusd=(dy>0).mean(),worst=dy.min()/1e4,best=dy.max()/1e4,ndays=len(dy),mon=mon,avg_inv=f['inv'][s].mean(),avg_max=mx.mean(),max_max=mx.max(),daily=dy)
out={}
print('=== 2026-01-01〜10-18 全体')
for k,f in F.items():
    a=summ(f); r=risk(f); out[k]=(a,r)
    print(f"{k:16s} 基準{f['thr']:.4f} R/日 {a['Rd']:.2f} 的中 {a['hit']*100:.2f}% 回収 {a['roi']*100:.2f}% 収支 {a['pl']:+.1f}万 | プラス日 {r['plusd']*100:.0f}% 連続マイナス日 {r['negrun']} 連続はずれ {r['miss']}R 最悪日 {r['worst']:+.1f}万 最大落ち込み {r['dd']:.1f}万 1Rの平均 {r['avg_inv']:.0f}円 1点の最大額 平均{r['avg_max']:.0f}円/最大{r['max_max']:.0f}円")
A,B=F['本番'],F['混ぜた形']
print('=== 月ごと（本番 / 混ぜた形）')
mo=pd.to_datetime(days).month.values; win=0
for mth in range(1,11):
    a=summ(A,mo==mth); b=summ(B,mo==mth); w=b['roi']>a['roi']; win+=w
    print(f"{mth}月 本番 {a['Rd']:.1f}R 的中{a['hit']*100:.1f}% 回収{a['roi']*100:.1f}% {a['pl']:+.1f}万 / 混ぜた形 {b['Rd']:.1f}R 的中{b['hit']*100:.1f}% 回収{b['roi']*100:.1f}% {b['pl']:+.1f}万 {'◯' if w else '×'}")
print('混ぜた形が回収で上回った月',win,'/ 10')
# 日ごとのブートストラップ
def daysum(f):
    s=f['s']; return np.stack([np.bincount(di[s],f['inv'][s],len(ud)),np.bincount(di[s],f['ret'][s],len(ud)),np.bincount(di[s],None,len(ud)),np.bincount(di[s],f['hit'][s].astype(float),len(ud))],1)
DA,DB=daysum(A),daysum(B); rng=np.random.default_rng(0); R=[]
for _ in range(5000):
    ix=rng.integers(0,len(ud),len(ud)); a=DA[ix].sum(0); b=DB[ix].sum(0)
    R.append([b[1]/b[0]-a[1]/a[0], b[3]/b[2]-a[3]/a[2], ((b[1]-b[0])-(a[1]-a[0]))/1e4])
R=np.array(R)
for i,nm in enumerate(['回収の差','的中の差','収支の差(万)']):
    print(f"{nm}: 中央 {np.median(R[:,i]):+.4f} 95%幅 [{np.quantile(R[:,i],.025):+.4f}, {np.quantile(R[:,i],.975):+.4f}] 混ぜた形が上の確率 {(R[:,i]>0).mean():.3f}")
# 同じ日のペア：日ごとの収支（1Rあたり）の勝ち日
pa=(DA[:,1]-DA[:,0]); pb=(DB[:,1]-DB[:,0]); print('日ごとの収支で混ぜた形が上の日', (pb>pa).mean(), '同じ', (pb==pa).mean())
pickle.dump(dict(F={k:{kk:vv for kk,vv in f.items() if kk in('s','inv','ret','hit','t','amt','conf')} for k,f in F.items()},out=out,R=R),open('/tmp/cmp1.pkl','wb'))
# 分け方ごと
def grp(nm,lab):
    print(f'=== {nm}（本番 / 混ぜた形：R/日・的中・回収・収支）')
    for g in pd.unique(lab):
        if g is None: continue
        a=summ(A,lab==g); b=summ(B,lab==g)
        if a.get('n',0)+b.get('n',0)<30: continue
        f=lambda x: f"{x['Rd']:.2f}R {x['hit']*100:.1f}% {x['roi']*100:.1f}% {x['pl']:+.1f}万" if x.get('n') else '—'
        print(f"  {str(g):14s} 本番 {f(a)} / 混ぜた形 {f(b)}")
grp('時間帯',tod); grp('水質',water); grp('レースの格',grade)
p1b=np.select([P1<0.5,P1<0.65,P1<0.8],['1号艇〜50%','1号艇50〜65%','1号艇65〜80%'],'1号艇80%〜'); grp('1号艇の強さ（本番の確率）',p1b)
payb=np.select([pay<1000,pay<2000,pay<5000],['〜1000円','1000〜2000円','2000〜5000円'],'5000円〜'); grp('当たった目の配当',payb)
grp('場',m.jcd.values.astype(int))
# 買い目の違い
both=A['s']&B['s']; oa=A['s']&~B['s']; ob=B['s']&~A['s']
ov=np.array([len(set(A['t'][i])&set(B['t'][i])) for i in np.where(both)[0]])
print('=== 買うレースの重なり: 両方',both.sum(),'本番だけ',oa.sum(),'混ぜた形だけ',ob.sum())
print('両方買うレースの13点の重なり 平均',ov.mean(),'13点とも同じ',(ov==13).mean(),'違いが1点',(ov==12).mean(),'2点',(ov==11).mean(),'3点以上',(ov<=10).mean())
for nm,msk in (('両方',both),('本番だけ',oa),('混ぜた形だけ',ob)):
    a=summ(A,msk); b=summ(B,msk)
    print(f"  {nm}: 本番 {a.get('n',0)}R 的中{a.get('hit',0)*100:.1f}% 回収{a.get('roi',0)*100:.1f}% {a.get('pl',0):+.1f}万 / 混ぜた形 {b.get('n',0)}R 的中{b.get('hit',0)*100:.1f}% 回収{b.get('roi',0)*100:.1f}% {b.get('pl',0):+.1f}万")
d1=both&A['hit']&~B['hit']; d2=both&~A['hit']&B['hit']
print('両方買って結果が分かれた: 本番だけ当たり',d1.sum(),'混ぜた形だけ当たり',d2.sum())
# 両方買ったレースで、金額のかけ方の差
s=both; print('両方買ったレース：本番の回収',A['ret'][s].sum()/A['inv'][s].sum(),'混ぜた形',B['ret'][s].sum()/B['inv'][s].sum())
