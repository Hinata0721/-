exec(open('wf2.py').read().split("F={}")[0])
o=pickle.load(open('/tmp/eq/wf_all.pkl','rb'))
M=np.full_like(T["C"],1/120); have=np.zeros(len(M),bool)
for k,v in o.items(): i=v['te']-nV; M[i]=v['MB']; have[i]=True
mon=days.dt.month.values
for th in (0.7432,0.7546,0.76):
    f=ev(M,5,th,have); s=f['s']
    for nm,mm in (('1-10月',mon>=1),('7-10月',mon>=7)):
        ss=s&mm; print(th,nm,f"{ss.sum()/days[T['ok']&lim&mm].dt.date.nunique():.1f}R/日 的中{f['hit'][ss].mean()*100:.1f}% 回収{f['ret'][ss].sum()/f['inv'][ss].sum()*100:.1f}% 収支{(f['ret'][ss].sum()-f['inv'][ss].sum())/1e4:+.1f}万")
