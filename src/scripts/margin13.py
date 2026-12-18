"""着差補正つき13点の並行記録（2026-12-12〜。表示・購入・本番の判定には使わない。ユーザーの依頼「記録して」）。
GPTの案「Margin13」：公式の競走成績（Kファイル）の決まり手タイムから、過去の着差（1着と2着・2着と3着・3着と4着の差、
上位3艇の速さ）を選手・選手×モーター・モーターごとに集め、本番の混ぜた形の120通りの確率を補正する。
- 使う過去：その日の2日前までのKファイルだけ（当日・前日の結果は使わない）。基準の着差の表は2022〜23年（work/margin13.json の ref）
- 係数21個（特徴7×3）は2025-07〜09の本番の混ぜた形で学習。補正は ±0.45 で止める
- 13点・確率の5乗に比例・3,600円・線は本番と同じ（work/margin13.json）。風4m超・データ不足は見送り（本番と同じ）
- 2026-01-01〜10-18の1回だけの採点：線0.7546で18.98R・的中81.50%・回収88.13%（本番の形 17.99R・81.70%・88.20%）。差は偶然の幅
もとのコードは GPT の kclock.py / model.py（読んで確かめた上で、必要な部分だけ書き直した）"""
import datetime as dt, json, math, os, re
import numpy as np, pandas as pd
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")
SITE = re.compile(r'^(\d{2})KBGN')
RACE = re.compile(r'^\s*(\d{1,2})R\s.*?H\s*(\d{3,4})m')
ROW = re.compile(r'^\s*0([1-4])\s+([1-6])\s+(\d{4})\s')
CLOCK = re.compile(r'^(\d)\.(\d\d)\.(\d)$')
KEY = ['date', 'jcd', 'rno']
_M = None
_TAB = {}

def model():
    global _M
    if _M is None: _M = json.load(open(f"{W}/margin13.json", encoding="utf-8"))
    return _M

def _text(path):
    import lhafile
    a = lhafile.Lhafile(path)
    name = next(n for n in a.namelist() if n.lower().endswith('.txt'))
    return a.read(name).decode('cp932', errors='replace')

def _parse(text, day):
    j = r = None
    for l in text.splitlines():
        a = SITE.match(l)
        if a: j = int(a[1]); r = None; continue
        if 'KEND' in l: j = r = None; continue
        a = RACE.match(l)
        if a: r = int(a[1]) if a[2] == '1800' else None; continue
        if not (j and r): continue
        m = ROW.match(l)
        if m is None: continue
        c = re.split(' +', l.strip())
        if len(c) < 10: continue
        try: motor = int(c[4]); course = int(c[7]); st = float(c[8])
        except ValueError: continue
        t = CLOCK.fullmatch(c[9])
        sec = 60 * int(t[1]) + int(t[2]) + int(t[3]) / 10 if t else np.nan
        if not 85 <= sec <= 160: sec = np.nan
        if 1 <= course <= 6 and 0 <= st < 1:
            yield (day, j, r, *map(int, m.groups()), motor, course, st, sec)

def _history(day, far, near):
    rows = []
    d0 = pd.Timestamp(day)
    for k in range(near, far + 1):
        d = d0 - pd.Timedelta(days=k)
        fn = f"{ROOT}/raw/K/k{d:%y%m%d}.lzh"
        if os.path.exists(fn):
            try: rows.extend(_parse(_text(fn), d))
            except Exception as e: print("WARN margin13 K", fn, e)
    return pd.DataFrame(rows, columns=['date', 'jcd', 'rno', 'finish', 'lane', 'toban', 'motor', 'course', 'st', 'seconds'])

def _observations(f, ref):
    # GPT の kclock.observations と同じ計算。基準の着差の表だけは固定（2022〜23年、margin13.json の ref）
    f = f.dropna(subset=['seconds']).copy()
    dup = f.duplicated(KEY + ['finish'], False) | f.duplicated(KEY + ['lane'], False)
    f = f.loc[~dup.groupby([f[k] for k in KEY]).transform('any')].sort_values(KEY + ['finish']).reset_index(drop=True)
    g = f.groupby(KEY, sort=False)
    gap = (g.seconds.shift(-1) - f.seconds).round(2)
    valid = (g.finish.shift(-1) == f.finish + 1) & gap.between(0, 9)
    rel = np.sign(g.course.shift(-1) - f.course); ds = g.st.shift(-1) - f.st
    h = pd.DataFrame(dict(pos=f.finish, course=rel, start=np.select([ds < -.05, ds > .05], [-1, 1], default=0), site=f.jcd,
                          gap=np.log1p(gap.clip(0, 4)).where(valid)))
    mu = np.zeros(len(f))
    for t in ref:
        cols = t['cols']; r = pd.DataFrame(t['rows'], columns=cols + ['sum', 'count'])
        for c in cols: r[c] = r[c].astype(float)
        hh = h[cols].astype(float)
        s = hh.merge(r, on=cols, how='left', sort=False).fillna(0)
        n = s['count'].to_numpy(); mu = (s['sum'].to_numpy() + t['k'] * mu) / np.maximum(n + t['k'], 1)
    diff = h.gap.to_numpy() - mu
    a = np.where(valid, diff, 0.); b = np.r_[0., a[:-1]]
    e = valid.to_numpy(); cnt = e.astype(int) + np.r_[0, e[:-1]].astype(int)
    f['margin'] = (a - b) / np.maximum(cnt, 1); f['margin'] = f.margin.where(cnt > 0)
    third = np.where(f.finish == 3, diff, np.nan)
    f['edge'] = np.where(f.finish == 4, -np.r_[np.nan, third[:-1]], third)
    t3 = f.seconds.where(f.finish <= 3); trio = t3.groupby([f[k] for k in KEY])
    pace = trio.transform('mean').where(trio.transform('count') == 3)
    anchor = pace.where(f.finish == 1).groupby([f.date, f.jcd]).transform('median')
    f['pace'] = (anchor - pace).clip(-2, 2).where(f.finish <= 3)
    return f

def day_table(day):
    """その日に使う集計（特徴ごとに、キー→[合計, 件数]）。1回の更新の中では1回だけ作る"""
    if day in _TAB: return _TAB[day]
    m = model(); lag = int(m['lag'])
    far = max(s[4] for s in m['specs']); near = lag
    obs = _observations(_history(day, far, near), m['ref'])
    d0 = pd.Timestamp(day); out = {}
    for name, keys, col, n_, f_, prior in m['specs']:
        lo, hi = d0 - pd.Timedelta(days=f_), d0 - pd.Timedelta(days=max(lag, n_))
        o = obs[(obs.date >= lo) & (obs.date <= hi)].dropna(subset=[col])
        gsum = o.groupby(keys)[col].agg(['sum', 'count'])
        out[name] = {tuple(int(v) for v in (k if isinstance(k, tuple) else (k,))): (float(r['sum']), float(r['count'])) for k, r in gsum.iterrows()}
    _TAB[day] = out
    return out

def features(day, jcd, roster):
    """roster：{枠(1〜6): (登録番号, モーター番号)}。6×7 の特徴（GPT の kclock.features と同じ値）"""
    m = model(); tab = day_table(day); x = np.zeros((6, len(m['specs'])))
    for li in range(6):
        tb, mo = roster[li + 1]
        for k, (name, keys, col, n_, f_, prior) in enumerate(m['specs']):
            val = dict(toban=tb, motor=mo, jcd=jcd); key = tuple(int(val[c]) for c in keys)
            s, c = tab[name].get(key, (0.0, 0.0)); x[li, k] = s / (prior + c)
    return x

def probs(CS, x, PERMS):
    m = model(); B = np.array(m['basis']); Wc = np.array(m['W'])
    x = x - x.mean(0, keepdims=True); x = np.clip(x / np.maximum(np.array(m['sd']), 1e-5), -3, 3)
    v = x @ Wc @ B.T                                  # 6×3（枠×着順）
    z = v[PERMS[:, 0], 0] + v[PERMS[:, 1], 1] + v[PERMS[:, 2], 2]
    p = np.asarray(CS, float); p = p / p.sum()
    z = z - np.sum(z * p)
    q = p * np.exp(np.clip(z, -m['clip'], m['clip'])); return q / q.sum()

def stakes(p13, budget):
    n = len(p13); rest = int(budget // 100) - n
    w = [v ** 5 for v in p13]; tot = sum(w) or 1.0
    x = [rest * v / tot for v in w]; b = [math.floor(v) for v in x]
    left = rest - sum(b); rem = sorted(range(n), key=lambda i: (-round(x[i] - b[i], 9), i))
    for i in rem[:left]: b[i] += 1
    return [100 * (1 + v) for v in b]

def record(CS, day, jcd, roster, wind, PERMS, hard, pkind):
    m = model(); N = int(m['N']); thr = float(m['thr'])
    P = probs(CS, features(day, jcd, roster), PERMS)
    o = np.argsort(-P, kind='stable')[:N]; p = P[o]; conf = float(p.sum())
    go = bool(conf >= thr and not hard and pkind == "main" and (wind or 0) <= m.get('max_wind', 4))
    out = dict(conf=round(conf, 5), thr=round(thr, 5), go=go)
    if go:
        out["combos"] = ["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]) for ci in o]
        out["stake"] = stakes([float(v) for v in p], float(m['budget']))
    return out
