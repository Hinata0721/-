exec(open('mx2.py').read().split('\nif __name__')[0])
S.update(pickle.load(open('/tmp/mx4_S.pkl','rb'))); S.update(pickle.load(open('/tmp/mx3_S.pkl','rb')))
for n in ('CH','CHb','BE','BEb'): line(n,S[n])
for names in (['BEb','R3'],['CHb','R3'],['BEb','CHb','R3']):
    C,ws=oof_blend(names,linear=True); line('lin '+'+'.join(names),C); print('  ',ws)
    C,ws=oof_blend(names); line('log '+'+'.join(names),C)
C,ws=oof_blend(['C','R3','CHb','BEb','lgb_all','xgb_all','cat_all','nn_all'],gate=True); line('gate all8(bag)',C)
