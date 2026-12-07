# レースごとに選ぶ形・場や時間帯ごとの補正・金額配分（mx2 の土台で）
import lightgbm as lgb
exec(open('mx2.py').read().split('\nif __name__')[0])
BRL,_=oof_blend(['BE','R3'],linear=True); S['BRL']=BRL
ALL8=['C','R3','CH','BE','lgb_all','xgb_all','cat_all','nn_all']
G8,_=oof_blend(ALL8,gate=True); S['G8']=G8
ok=V["ok"]&(V["ci"]>=0); ci=np.maximum(V["ci"],0)
print('--- レースごとに1つ選ぶ（どれが一番当たりに高い確率をつけるかを予想）',flush=True)
cand=['C','R3','BE','BRL']; LP=np.stack([lg(S[n])[np.arange(len(ci)),ci] for n in cand],1)
F=np.concatenate([racef(V,S['C']),V["m"].jcd.values.astype(float)[:,None]]+[np.sort(S[n],1)[:,::-1][:,:3] for n in cand],1)
y=LP.argmax(1); out=np.zeros_like(V["C"]); soft=np.zeros_like(V["C"])
for i in (0,1):
    fm,tm=MS[1-i]&ok,MS[i]
    b=lgb.train(dict(objective='multiclass',num_class=len(cand),learning_rate=0.03,num_leaves=15,min_data_in_leaf=200,verbose=-1),lgb.Dataset(F[fm],y[fm]),300)
    pr=b.predict(F[tm]); pick=pr.argmax(1); Cs=np.stack([S[n][tm] for n in cand],0)
    out[tm]=Cs[pick,np.arange(tm.sum())]; soft[tm]=(pr.T[:,:,None]*Cs).sum(0)
line('選ぶ形（1つ選ぶ）',out); line('選ぶ形（予想の割合で混ぜる）',soft)
print('--- 場ごと・時間帯ごとの補正（確率のとがり具合を場×朝昼夜で直す）',flush=True)
jcd=V["m"].jcd.values.astype(int); rg=np.digitize(V["m"].rno.values.astype(int),[5,9])
def calib(base,keyv,nk,l2=1e-2):
    L=lg(S[base]); outc=np.zeros_like(L)
    for i in (0,1):
        fm,tm=MS[1-i]&ok,MS[i]
        tau=torch.zeros(nk,requires_grad=True); Lt=torch.tensor(L[fm],dtype=torch.float32); kt=torch.tensor(keyv[fm]); yt=torch.tensor(ci[fm])
        o=torch.optim.LBFGS([tau],max_iter=200,line_search_fn='strong_wolfe')
        def cl():
            o.zero_grad(); l=torch.nn.functional.cross_entropy(Lt*torch.exp(tau[kt])[:,None],yt)+l2*(tau**2).sum(); l.backward(); return l
        o.step(cl); t=np.exp(tau.detach().numpy()); outc[tm]=norm(L[tm]*t[keyv[tm]][:,None])
    return outc
for base in ('BRL','G8','R3'):
    line(f'{base} 場で補正',calib(base,jcd,25)); line(f'{base} 場×朝昼夜で補正',calib(base,jcd*3+rg,75)); line(f'{base} 全体の温度だけ',calib(base,np.zeros(len(jcd),int),1))
print('--- 13点の中の金額配分',flush=True)
for base in ('R3','BRL','G8'):
    for a in (2,3,4,5,6,8): line(f'{base} p^{a}',S[base],a=a)
    for m in ([1.5]+[1]*12,[1.3,1.2,1.1]+[1]*10,[1]*7+[1.3]*6,[1]*10+[1.5]*3):
        line(f'{base} p^5 順位の倍率 {m[:4]}..{m[-2:]}',S[base],a=5,mult=np.array(m))
pickle.dump({k:S[k] for k in ('BRL','G8')},open('/tmp/mx3_S.pkl','wb'))
