"""ChatGPT の Trio20（3連単13点の独立モデル）の並行記録（2026-12-12〜。表示・購入・本番の判定には使わない。ユーザーの依頼「Trio20も記録して」）。
- 本番の確率は使わない独立のモデル。6艇から上位3艇の組20通り×着順6通り＝120通りの確率（src/scripts/trio20pkg/、ChatGPT のコードをそのまま）。
- 学習 2022-01〜2025-06、止めどき 2025-07〜08、温度 2025-09、線は 2025-10〜12 で1日18R（0.7399）。重みと設定は work/trio20/（lock.json）。
- 入力：当日の番組表（raw/B）、締切前の直前情報（展示タイム6艇・展示ST・展示進入・チルト・風・波）、
  2日前までの公式成績（raw/K）で積み上げた過去の成績（work/trio20/state.pkl.gz の続きから足していく）。
- 見送り：直前の風速が4m超か不明、展示タイムが6艇そろわない、番組表がそろわないとき（ChatGPT の決まりどおり）。
- 13点すべて100円以上、残り23口は確率の5乗に比例（1R 3,600円）。
- 2026-01-01〜10-18 の1回だけの採点：18.71R・的中81.25%・回収88.83%（本番 17.99R・81.70%・88.20%）。差は偶然の幅。
"""
import gzip, json, os, pickle
import numpy as np, pandas as pd
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work", "trio20")
_M = None
_DAY = {}

def model():
    global _M
    if _M is None:
        from trio20pkg import network as net
        cfg = json.load(open(f"{W}/lock.json", encoding="utf-8"))
        nets = []
        for fn in cfg["networks"]:
            with np.load(f"{W}/{fn}", allow_pickle=False) as f: nets.append({k: f[k] for k in f.files})
        st = cfg["stats"]
        m = np.zeros(10000, dtype=np.int32); m[st["ids"]] = np.arange(len(st["ids"])) + 1
        _M = dict(net=net, nets=nets, scale=cfg["scale"], thr=float(cfg["threshold"]),
                  mean=np.asarray(st["mean"], dtype="f"), sd=np.asarray(st["sd"], dtype="f"), idmap=m)
    return _M

def _state(day):
    """その日の朝の過去成績（2日前までのKファイル）。保存済みの続きから足す。1回の更新の中では日ごとに1回だけ作る"""
    from trio20pkg.sources import index, results
    with gzip.open(f"{W}/state.pkl.gz", "rb") as f: s = pickle.load(f)
    hist, through = s["history"], s["through"]
    limit = str((pd.Timestamp(day) - pd.Timedelta(days=2)).date())
    kd = index(ROOT, "K")
    for d in sorted(k for k in kd if through < k <= limit):
        hist.update(pd.Timestamp(d).toordinal(), results(kd[d]))
    return hist

def _roster(day):
    from trio20pkg.sources import index, program_reader
    bd = index(ROOT, "B"); d = str(pd.Timestamp(day).date())
    return program_reader(ROOT, False)(bd[d]) if d in bd else {}

def _today(day):
    d = str(pd.Timestamp(day).date())
    if d not in _DAY: _DAY.clear(); _DAY[d] = dict(hist=_state(d), roster=_roster(d))
    return _DAY[d]

def _num(v):
    try: return float(v) if v is not None and v != "" else np.nan
    except (TypeError, ValueError): return np.nan

def _get(dct, l):
    dct = dct or {}
    return dct.get(l) or dct.get(str(l)) or {}

def pre_row(jcd, rno, info):
    """直前情報（scrape_official.parse_beforeinfo の形）→ Trio20 の1行（学習時と同じ列）"""
    info = info or {}; wx = info.get("weather") or {}
    row = dict(jcd=int(jcd), rno=int(rno), wind=_num(wx.get("wind")), wave=_num(wx.get("wave")))
    for l in range(1, 7):
        b = _get(info.get("boats"), l); s = _get(info.get("st"), l)
        row[f"ex{l}"] = _num(b.get("ex_time")); row[f"tilt{l}"] = _num(b.get("tilt"))
        row[f"st{l}"] = _num(s.get("st")); row[f"course{l}"] = _num(s.get("course"))
    return row

def reason(row):
    ex = np.array([row[f"ex{l}"] for l in range(1, 7)])
    if not (np.isfinite(ex).all() and (ex >= 4).all() and (ex <= 10).all()): return "exhibition"
    if not (np.isfinite(row["wind"]) and 0 <= row["wind"] <= 4): return "wind"
    return "ok"

def probs(day, row, boats):
    from trio20pkg.history import race_features
    M = model(); net = M["net"]; hist = _today(day)["hist"]
    z, ids = race_features(hist, pd.Timestamp(day).toordinal(), row, boats)
    x = z[None].astype("f").copy(); ids = np.asarray([ids], np.int32)
    sd = M["sd"]
    x[:, :, :-30] = np.where(sd > 1e-5, ((x[:, :, :-30] - M["mean"]) / sd.clip(1e-5)).clip(-4, 4), 0.)
    ids = M["idmap"][ids]
    lg = sum(net.predict(w, x, ids) for w in M["nets"]) / len(M["nets"])
    return net.probabilities(lg, M["scale"])[0]

def tickets(p):
    ix = np.argsort(-p, kind="stable")[:13]; v = p[ix]
    w = v ** 5; x = 23 * w / w.sum(); b = np.floor(x).astype(int)
    order = np.argsort(-np.round(x - b, 9), kind="stable")
    units = 1 + b + (np.argsort(order) < (23 - b.sum()))
    assert units.min() >= 1 and units.sum() == 36
    return ix, units, float(v.sum())

def record_with_probs(day, jcd, rno, info):
    """record と同じ記録に加えて、120通りの確率（trio20pkg の LABEL の並び）を返す。出せない時は None（2026-12-14〜、20R版の並行記録で使う）"""
    row = pre_row(jcd, rno, info); why = reason(row)
    boats = _today(day)["roster"].get((int(jcd), int(rno)))
    if boats is None: return dict(go=False, skip="roster"), None
    if why != "ok": return dict(go=False, skip=why), None
    M = model(); p = probs(day, row, boats)
    ix, u, conf = tickets(p)
    return dict(go=bool(conf >= M["thr"]), conf=round(conf, 5), thr=round(M["thr"], 4),
                combos=[str(M["net"].LABEL[i]) for i in ix], stake=[int(100 * v) for v in u]), np.asarray(p, float)

def record(day, jcd, rno, info):
    """1レース分の記録（item["trio20"]）。go が真なら Trio20 が買う13点（お金は使わない）"""
    return record_with_probs(day, jcd, rno, info)[0]
