# 入れる前の調査：月ごと・7〜10月・悪い日（wf2.pkl の形を使う）
import numpy as np, pandas as pd, pickle
P=pickle.load(open('/tmp/t8_P.pkl','rb')); V,T=P['main']
days=pd.to_datetime(T["m"].date).values
F=pickle.load(open('/tmp/eq/wf2.pkl','rb'))
NM={'本番':'今の本番','本番5':'買い方だけ変える','最初':'混ぜた形（テストした形）','all':'混ぜた形（毎月学び直し・本番に近いやり方）'}
def stats(f,mask=None):
    s=f['s'].copy()
    if mask is not None: s&=mask
    d=pd.DataFrame(dict(d=days[s],i=f['inv'][s],r=f['ret'][s],h=f['hit'][s]))
    g=d.groupby('d').agg(i=('i','sum'),r=('r','sum'))
    pl=(g.r-g.i); cum=pl.cumsum(); dd=(cum.cummax().clip(lower=0)-cum).max()
    neg=(pl<0).astype(int); run=0;mx=0
    for v in neg: run=run+1 if v else 0; mx=max(mx,run)
    h=d.h.values; mr=0;r=0
    for v in h: r=0 if v else r+1; mr=max(mr,r)
    # 7日ごと
    wk=pl.groupby(pd.to_datetime(pl.index).to_period('W')).sum()
    return dict(n=len(d),hit=d.h.mean(),roi=d.r.sum()/d.i.sum(),pl=(d.r.sum()-d.i.sum()),worst=pl.min(),negrun=mx,missrun=mr,dd=dd,plusday=(pl>0).mean(),worstwk=wk.min(),avgR=d.i.mean())
mon=pd.DatetimeIndex(days).month
print('=== 7〜10月（2026-07-01〜10-18）')
for k in NM:
    x=stats(F[k],(mon>=7)); print(f"{NM[k]:24s} {x['n']}R 的中{x['hit']*100:.1f}% 回収{x['roi']*100:.1f}% 収支{x['pl']/1e4:+.1f}万")
print('=== 月ごと 回収（的中）')
for m in range(1,11):
    print(f"{m:2d}月 "+" / ".join(f"{NM[k][:6]} {stats(F[k],mon==m)['roi']*100:5.1f}%({stats(F[k],mon==m)['hit']*100:.0f}%)" for k in NM))
print('=== 悪い日・連敗（全期間 1〜10月）')
for k in NM:
    x=stats(F[k]); print(f"{NM[k]:24s} 最悪の日{x['worst']/1e4:+.1f}万 最悪の週{x['worstwk']/1e4:+.1f}万 連続マイナス日{x['negrun']} 連続はずれ{x['missrun']}R 最大落ち込み{x['dd']/1e4:.0f}万 プラス日{x['plusday']*100:.0f}% 1Rの平均{x['avgR']:.0f}円")
