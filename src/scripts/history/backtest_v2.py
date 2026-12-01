import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""Per-race backtest rows for v1.3 rules (valid & test). Stakes: probability-proportional, budget 2,400.
mode a: 12 tickets.  mode b: drop tickets whose payout-if-hit < 90% of total stake (uses 締切時オッズ; see caveat)."""
import pandas as pd, numpy as np, sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ROOT + '/src/scripts')
from model import PERMS
from scrape_official import fetch, parse_odds3t
W = ROOT + '/work'
cfg = json.load(open(f'{W}/engine_config.json'))
f = pd.read_parquet(f'{W}/features.parquet', columns=['date', 'jcd', 'rno', 'rc_n', 'motor_2'])
g = f.groupby(['date', 'jcd', 'rno']).agg(rc_min=('rc_n', 'min'), motor_min=('motor_2', 'min')).reset_index()

def stake(p, odds, budget, minpay):
    keep = list(range(len(p)))
    while keep:
        w = np.array([p[i] for i in keep]); w = w / w.sum()
        amt = np.maximum(100, np.round(budget * w / 100) * 100); tot = amt.sum()
        if minpay is None: return keep, amt
        bad = [k for k, (i, a) in enumerate(zip(keep, amt)) if odds[i] is None or a * odds[i] < minpay * tot]
        if not bad: return keep, amt
        keep = [i for k, i in enumerate(keep) if k not in bad]
    return [], np.array([])

for nm in ['valid', 'test']:
    e = pd.read_pickle(f'{W}/extra_{nm}_v2.pkl'); e = e[e.have]
    e = e[(e.axis_course == e.axis) & (e.parts_axis.fillna("") == "") & (e.wind_bi.fillna(0) <= 4)]
    e = e.merge(g, on=['date', 'jcd', 'rno'], how='left')
    e = e[(e.rc_min >= 1) & (e.motor_min > 0)]
    rows = []
    for _, x in e.iterrows():
        o, _ = parse_odds3t(fetch('odds3t', x.date.strftime('%Y%m%d'), int(x.jcd), int(x.rno)))
        cum = np.array(x.cum); p = np.diff(np.concatenate([[0], cum]))[:12]
        combos = ['%d-%d-%d' % tuple(PERMS[i] + 1) for i in x.order[:12]]
        od = [o.get(c) for c in combos]
        r = dict(date=x.date, jcd=int(x.jcd), rno=int(x.rno), conf=float(cum[11]), tri=x.tri, tri_pay=x.tri_pay, rank_actual=int(x.rank_actual))
        for m, mp in [('a', None)]:
            keep, amt = stake(p, od, 2400, mp)
            r[f'{m}_n'] = len(keep); r[f'{m}_inv'] = float(amt.sum()) if len(keep) else 0.0
            ret = 0.0; hit = False
            for i, a in zip(keep, amt):
                if combos[i] == x.tri: hit = True; ret = a / 100 * x.tri_pay
            r[f'{m}_hit'] = hit; r[f'{m}_ret'] = ret
        rows.append(r)
    d = pd.DataFrame(rows); d.to_parquet(f'{W}/bt_v2_{nm}.parquet')
    for m in 'a':
        s = d[d[f'{m}_n'] > 0]
        print(nm, m, len(s), round(s[f'{m}_hit'].mean(), 4), round(s[f'{m}_ret'].sum() / s[f'{m}_inv'].sum(), 4), round(s[f'{m}_n'].mean(), 1))
