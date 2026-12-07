# 連鎖(CH)と改良形(R3)の混ぜる割合を 2025H2 の「反対側で学んだ予想」で決める（2026は見ない）
exec(open('mx2.py').read().split('\nif __name__')[0])
ok=V["ok"]&(V["ci"]>=0); ci=np.maximum(V["ci"],0)
for i,nm in ((0,'7-9月'),(1,'10-12月'),(None,'全体')):
    m=ok if i is None else ok&MS[i]
    best=max(((np.log(np.clip(w*S['CH'][m]+(1-w)*S['R3'][m],1e-12,1))[np.arange(m.sum()),ci[m]].mean(),w) for w in np.arange(0,1.001,0.05)))
    bl=max(((np.log(np.clip(norm(w*lg(S['CH'][m])+(1-w)*lg(S['R3'][m])),1e-12,1))[np.arange(m.sum()),ci[m]].mean(),w) for w in np.arange(0,1.001,0.05)))
    print(nm,'確率平均 最良w',round(best[1],2),round(best[0],5),'| 対数平均 最良w',round(bl[1],2),round(bl[0],5))
for w in (0.5,0.6,0.7,0.75,0.8,0.85,0.9,1.0):
    C=w*S['CH']+(1-w)*S['R3']; line(f'確率平均 連鎖{w:.2f}',C)
for w in (0.6,0.8):
    C=norm(w*lg(S['CH'])+(1-w)*lg(S['R3'])); line(f'対数平均 連鎖{w:.2f}',C)
