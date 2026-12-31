"""シミュレーション入りの新モデル（sim56）を本番の横で記録するだけのプログラム（2026-12-31〜。ユーザーの返事「まず記録」）。
表示・購入・本番の判定・金額には一切使わない。predict.py が終わったあとに別に動き、失敗しても時間切れでも本番とサイトには影響しない（refresh.sh で timeout 付き・|| echo）。

- 公式サイトへの取得はしない。predict.py がその回に残した snapshots（直前情報・出走表・オッズ）と、公式ダウンロードの番組表・成績だけを使う。
- 1レースごとに 進入順 → スタート → 着順 を DRAWS 回引いて平均した確率と、本番の25R線の120通りを重み付きで合わせる（work/sim56/recipe.json）。
  乱数はレース番号で固定なので、同じ入力なら何回計算しても同じ答え。
- 周回短縮（1200m）と天気（雨）は直前情報の保存に無いので、いつも 1800m・雨なしとして計算する。
- 当日のオッズは、そのレースの目・金額・自信度には使わない（同じ場の前のレースのオッズは、流れを見る入力にだけ使う）。
- 13点・1R 3,600円。線は3つ（30R・19R・13R）。13点と金額は3つとも同じで、買うレースの数だけが違う。
- 記録：snapshots/sim56/日付.jsonl（締切前の最後の行を使う）、まとめ：snapshots/sim56/record.json（sim56_tally.py）。
やめるとき：refresh.sh の sim56 の行を消す（本番には影響しない）"""
import copy, datetime as dt, gzip, json, os, re, sys, time, unicodedata
import numpy as np, pandas as pd
ROOT = os.environ.get("YOSO_ROOT", os.getcwd()); sys.path.insert(0, ROOT + "/src/scripts")
import sim56_feat as FT, sim56_net as NT
W = f"{ROOT}/work/sim56"; OUT = f"{ROOT}/snapshots/sim56"; JST = dt.timezone(dt.timedelta(hours=9))
DRAWS = int(os.environ.get("SIM56_DRAWS", "4000")); LIMIT = float(os.environ.get("SIM56_LIMIT", "75"))
COMBO = ["%d-%d-%d" % tuple(int(v) + 1 for v in p) for p in FT.P]; CIX = {c: i for i, c in enumerate(COMBO)}
KIM = {"逃げ": 1, "差し": 2, "まくり": 3, "まくり差し": 4, "抜き": 5, "恵まれ": 6}; CLS = {"A1": 1, "A2": 2, "B1": 3, "B2": 4}; GRADE = {"SG": 1, "G1": 2, "G2": 3, "G3": 4}
nk = lambda s: unicodedata.normalize("NFKC", str(s or ""))

def num(v):
    try: return float(v) if v is not None and v != "" else np.nan
    except (TypeError, ValueError): return np.nan

def snaps(day):
    """その日の snapshots を古い順に（途中で切れた行は飛ばす）"""
    fn = f"{ROOT}/snapshots/{day[:4]}/{day[5:7]}/{day.replace('-', '')}.jsonl.gz"; out = []
    if not os.path.exists(fn): return out
    try:
        with gzip.open(fn, "rt", encoding="utf-8") as f:
            for l in f:
                try: out.append(json.loads(l))
                except ValueError: pass
    except (EOFError, OSError) as e: print("WARN sim56 snapshots が途中まで", day, e)
    return out

def program(day, B):
    """その日の番組表 → レースごとの配列（学習の時と同じ数え方）"""
    br, bb = B; br = br[br.date == day]; bb = bb[(bb.date == day) & bb.lane.between(1, 6)]; full = bb.groupby(["jcd", "rno"]).lane.transform("size") == 6; bb = bb[full].sort_values(["jcd", "rno", "lane"])
    r = br.set_index(["jcd", "rno"]); keys = [k for k in bb[["jcd", "rno"]].drop_duplicates().itertuples(index=False, name=None) if k in r.index]; idx = {k: i for i, k in enumerate(keys)}; bb = bb[[(j, n) in idx for j, n in zip(bb.jcd, bb.rno)]]; n = len(keys)
    col = lambda c: bb[c].to_numpy(dtype=float).reshape(n, 6); final = {k[0] for k in keys if "優勝" in r.loc[k].b_race_name and "準" not in r.loc[k].b_race_name}; name = [r.loc[k].b_race_name for k in keys]
    dn = [9 if k[0] in final else int((re.search(r"第\s*(\d+)日", nk(r.loc[k].title)) or [0, 3])[1]) for k in keys]
    return dict(day=int(day.replace("-", "")), ord=pd.Timestamp(day).toordinal(), keys=keys, idx=idx, jcd=np.array([k[0] for k in keys], int), rno=np.array([k[1] for k in keys], int), rid=np.clip(col("toban"), 0, 9999).astype(int), mot=np.clip(np.nan_to_num(col("motor")), 0, 999).astype(int),
                sub=[sub_of(s) for s in name], dayno=np.array(dn, float), deadline=[r.loc[k].deadline for k in keys], b=dict(cls=np.array([CLS.get(c, 4) for c in bb.cls]).reshape(n, 6), **{c: col(c) for c in ("age", "weight", "nat_win", "nat_2", "loc_win", "loc_2", "motor_2", "boat_2", "boat")}))

def sub_of(name):
    """番組表のレース名は6文字で切れているので、学習の時の名前（予選・選抜）に戻す。後ろの「進入固定」は付けない"""
    x = (name.split() or [""])[0]
    return x + "選" if len(x) == 6 and x.endswith("予") else x + "抜" if len(x) == 6 and x.endswith("選") and not re.search("[予特一]選$", x) else x

def pre(line):
    """直前情報の1行 → 展示タイム・展示ST・進入・チルト"""
    bi = line.get("beforeinfo") or {}; bo, st = bi.get("boats") or {}, bi.get("st") or {}; g = lambda d, l: d.get(str(l)) or d.get(l) or {}
    return tuple(np.array([num(g(d, l).get(k)) for l in range(1, 7)]) for d, k in ((bo, "ex_time"), (st, "st"), (st, "course"), (bo, "tilt")))

def odds_vec(o): return np.array([num((o or {}).get(c)) for c in COMBO])
def q_of(line_odds): return FT.odds_q(np.nan_to_num(odds_vec(line_odds))[None])[0]

def past_day(day, B, K):
    """終わった日の全レース（番組表・公式成績・締切前に保存した直前情報とオッズ）"""
    D = program(day, B); n = len(D["keys"]); kr, kb = K; kb = kb[kb.date == day]; kr = kr[kr.date == day]
    for c in ("fin", "crs", "st", "ex", "est", "tilt"): D[c] = np.full((n, 6), np.nan)
    D["tech"] = np.full(n, np.nan); D["q"] = np.full((n, 120), np.nan); D["has_k"] = len(kb) > 0; O = np.zeros((n, 120))
    for x in kb.itertuples():
        i = D["idx"].get((x.jcd, x.rno))
        if i is None or not 1 <= x.lane <= 6: continue
        l = int(x.lane) - 1; D["fin"][i, l] = float(x.finish_raw) if str(x.finish_raw).isdigit() else 9.; D["crs"][i, l] = num(x.course); D["st"][i, l] = num(x.st_race); D["ex"][i, l] = num(x.ex_time)
        if str(x.finish_raw).startswith("F") and D["st"][i, l] > 0: D["st"][i, l] *= -1
    for x in kr.itertuples():
        i = D["idx"].get((x.jcd, x.rno)); D["tech"][i] = KIM.get(x.kimarite, np.nan) if i is not None else np.nan
    for s in snaps(day):
        i = D["idx"].get((s["jcd"], s["rno"]))
        if i is None: continue
        ex, est, _, tilt = pre(s); D["est"][i], D["tilt"][i] = est, tilt; D["ex"][i] = np.where(np.isfinite(ex), ex, D["ex"][i]); v = np.nan_to_num(odds_vec(s.get("odds3t")))
        if (v > 0).sum() >= 115: O[i] = v
    D["q"] = FT.odds_q(O); return D

def advance(st, day, B, K):
    """保存してある状態を、その日の前日まで進める。前日の成績がまだ出ていない時はその手前で止める（stale 日数を返す）"""
    d = pd.Timestamp(str(st.through)) + pd.Timedelta(days=1); end = pd.Timestamp(day); stale = 0
    while d < end:
        x = d.strftime("%Y-%m-%d"); D = past_day(x, B, K)
        if len(D["keys"]):
            if not D["has_k"]: stale = (end - d).days; print(f"sim56 {x} の公式成績がまだ無い（{stale}日前までで計算）"); break
            st.feats(D); st.update(D)
        d += pd.Timedelta(days=1)
    return stale

def base25(day, k):
    """今の本番25R線の120通り（Trio20 が無いレースは混ぜた形の確率）"""
    for fn, f in (("allin25_p120", "q"), ("pool20_p120", "prod")):
        try:
            x = BASE.setdefault(fn, json.load(open(f"{ROOT}/snapshots/{fn}/{day}.json", encoding="utf-8"))).get(f"{k[0]}-{k[1]}") or {}
            if x.get(f): return np.array(x[f], float), x.get("at"), fn
        except (OSError, ValueError): pass
    return None, None, None
BASE = {}

def alloc_even(p, h, s=1.5, k=1.3):
    """もう1つの金額の配り方（同じ13点・3,600円・各100円以上）。割の良い目に寄せつつ、どの目が来ても戻りの差が大きくなりすぎないようにする。
    戻り額の目安 = A − B/割の良さ。s, k は 2024-07〜2025-12 だけで決めた（平均の回収は同じで、大負けの日が減る）。記録だけに使う"""
    p = np.maximum(np.asarray(p, float), 1e-12); h = np.maximum(np.asarray(h, float), 1e-7); e = (p / h) ** s; x = h * np.maximum(1 - (p * e).sum() / p.sum() / (k * e), 0)
    if x.sum() <= 0: x = h
    x = 36 * x / x.sum()
    for _ in range(31): v = np.maximum(x - 1, 0); x = 1 + v * 23 / max(v.sum(), 1e-9)
    u = np.floor(x + 1e-9); r = int(36 - u.sum()); u[np.argsort(-np.round(x - u, 9), kind="stable")[:r]] += 1
    return [int(v) * 100 for v in u]

def alloc(p, h, a, b):
    lw = a * np.log(np.maximum(p, 1e-12)) + b * (np.log(np.maximum(p, 1e-12)) - np.log(np.maximum(h, 1e-7))); w = np.exp(lw - lw.max()); x = 23 * w / w.sum(); u = np.floor(x); r = int(23 - u.sum()); u[np.argsort(-np.round(x - u, 9), kind="stable")[:r]] += 1
    return [int(v) for v in (u + 1) * 100]

class Model:
    def __init__(s):
        s.rc = json.load(open(f"{W}/recipe.json", encoding="utf-8")); s.nets = {k: NT.load(f"{W}/net_{k}.npz") for k in ("q1", "q2", "t1", "t2")}; z = np.load(f"{W}/norm.npz"); s.N = {k: z[k] for k in z.files}; s.fem = set(int(v) for v in s.N["female"])
    def probs(s, U, j, tb, keys, draws):
        X = (NT.sim_lp(s.nets["t1"], U[:, :, :372], j, tb, keys, draws) + NT.sim_lp(s.nets["t2"], U, j, tb, keys, draws, seed=57)) / 2; H = (NT.net_lp(s.nets["q1"], U[:, :, :234], j, tb) + NT.net_lp(s.nets["q2"], U[:, :, :234], j, tb)) / 2; H = np.exp(H - H.max(1, keepdims=True)); return X, H / H.sum(1, keepdims=True)

def trio_hist(day):
    """Trio20 の過去成績（2日前まで。着差・ペースの履歴）。作れない時は None"""
    try:
        import trio20 as T; return T._today(day)
    except Exception as e: print("WARN sim56 着差の履歴なし", str(e)[:100]); return None

def inputs(day, D, F3, lines, todo, M, grades, results, th):
    """todo の各行（レースの直前情報）を学習の時と同じ入力 (n,6,398) に直す。使えない行は理由つきで外す"""
    S2, S4, S5 = F3; ok, bad, bp, bv, wv, sd, vt, H, hk = [], [], [], [], [], [], [], [], []; t12 = []
    for n, s in enumerate(todo):
        k = (s["jcd"], s["rno"]); i = D["idx"].get(k); ex, est, crs, tilt = pre(s)
        if i is None: bad.append((s, "番組表に無い")); continue
        if not (np.isfinite(ex).all() and (ex > 5).all() and (ex < 9).all()): bad.append((s, "展示タイムが6艇そろわない")); continue
        rl = s.get("racelist") or {}; g = lambda l: rl.get(str(l)) or rl.get(l) or {}; b = D["b"]; w = (s.get("beforeinfo") or {}).get("weather") or {}
        if num(w.get("wind")) != num(w.get("wind")) or sum(1 for l in range(1, 7) if g(l).get("nat")) < 6: bad.append((s, "水面気象か出走表が無い")); continue
        X, V = np.full((6, 18), np.nan), np.full((6, 6), np.nan); f = lambda l, a, c: num((g(l).get(a) or {}).get(c))
        for l in range(1, 7):
            q = l - 1; m = re.search(r"([\d.]+)kg", str((g(l).get("series_raw") or [["", "", ""]])[0][2:3])); kg = float(m[1]) if m else b["weight"][i, q]; lo = 47 if int(D["rid"][i, q]) in M.fem else 52
            X[q] = [b["cls"][i, q], b["age"][i, q], kg, num(g(l).get("F")), num(g(l).get("L")), num(g(l).get("avg_st")), b["nat_win"][i, q], b["nat_2"][i, q], f(l, "nat", "r3"), b["loc_win"][i, q], b["loc_2"][i, q], f(l, "loc", "r3"), D["mot"][i, q], f(l, "motor", "r2"), f(l, "motor", "r3"), b["boat"][i, q], f(l, "boat", "r2"), f(l, "boat", "r3")]
            V[q] = [crs[q], est[q], kg, max(0., lo - kg), ex[q], tilt[q]]
        m = re.search(r"is-wind(\d+)", w.get("wind_dir_class") or ""); F, G = today(day, D, i, s, ex, est, lines, results); h, hv = np.zeros((6, 26)), False
        try:
            bt = th["roster"].get(k) if th else None
            if bt: h = np.array([th["hist"].row(D["ord"], k[0], l, bt[l])[:26] for l in range(6)], float); hv = True
        except Exception as e: print("WARN sim56 着差の履歴", k, str(e)[:80])
        ok.append((s, i)); bp.append(X); bv.append(V); wv.append([num(w.get("wind")), float(m[1]) if m else 17., num(w.get("wave")), np.nan, num(w.get("temp")), num(w.get("water"))]); sd.append(F); vt.append(G); H.append(h if hv else np.full((6, 26), np.nan)); hk.append(hv)
    if not ok: return None, [], bad
    ii = np.array([i for _, i in ok]); hhmm = [D["deadline"][i].split(":") for i in ii]
    R = dict(bp=np.array(bp), bv=np.array(bv), wv=np.array(wv), grade=np.array([GRADE.get(grades.get(D["keys"][i]), 5) for i in ii]), dayno=D["dayno"][ii], dist=np.full(len(ii), 1800.), sub=[D["sub"][i] for i in ii], rno=D["rno"][ii], month=np.full(len(ii), int(day[5:7])), hour=np.array([int(a) * 60 + int(c) for a, c in hhmm]))
    N = M.N; u = FT.norm_u(FT.block_u(S2[ii], R), json.loads(str(N["names_u"]))); t = FT.block_3(np.array(sd), np.array(vt), np.array(H), hk, json.loads(str(N["names_3"]))); a, c = FT.block_45(S4[ii], S5[ii], N); return np.concatenate([u, t, a, c], 2), ok, bad

def today(day, D, i, s, ex, est, lines, results):
    """同じ日の前の走りと、その場の流れ。締切前にもう出ている結果だけ（この行を取った時刻まで）"""
    k = D["keys"][i]; at = s["at"]; runs, seen = [], {}; P = FT.P
    def last(r):
        c = [x for x in lines.get((k[0], r), []) if x["at"] <= at]; return c[-1] if c else None
    def res(r):
        x = results.get(f"{k[0]}-{r}") or {}; return x.get("tri") if x.get("tri") and str(x.get("at", ""))[11:16] <= at else None
    info = {}
    for r in range(1, k[1] - 1):
        x = last(r)
        if x is None: continue
        e, t, _, _ = pre(x); q = q_of(x.get("odds3t")); info[r] = (e, t, q); y = res(r)
        if not (y and np.isfinite(e).all()): continue
        f = int(y.split("-")[0]) - 1; m = [q[P[:, 0] == l].sum() if np.isfinite(q[0]) else v for l, v in enumerate((.55, .13, .13, .19 / 3, .19 / 3, .19 / 3))]
        runs.append([r, (f == 0) - m[0], (f in (1, 2)) - m[1] - m[2], (f > 2) - sum(m[3:]), np.nan, e.mean()])
    bo = (s.get("beforeinfo") or {}).get("boats") or {}; sts = {}
    for l in range(6):
        u = int(D["rid"][i, l]); w = [(D["rno"][z], z, int(np.where(D["rid"][z] == u)[0][0])) for z in np.where((D["jcd"] == k[0]) & (D["rno"] <= k[1] - 2))[0] if u in D["rid"][z]]
        if not w: continue
        r, z, j = max(w); pv = (bo.get(str(l + 1)) or bo.get(l + 1) or {}).get("prev") or {}; g = lambda c: nk((pv.get(c) or [""])[-1]).strip(); fin = c_ = np.nan; t = np.nan
        if re.sub(r"\D", "", g("R")) == str(r) and g("finish"):
            fin = float(g("finish")) if g("finish").isdigit() else 9.; c_ = num(g("course")); v = g("st"); t = num(re.sub(r"[^\d.]", "", v)); t = -t if v.startswith("F") else t
            if abs(t) < .6: sts.setdefault(int(r), []).append(t)
        elif res(int(r)): y = res(int(r)).split("-"); fin = float(y.index(str(j + 1)) + 1) if str(j + 1) in y else 5.
        if not np.isfinite(fin) or int(r) not in info or not np.isfinite(info[int(r)][0]).all(): continue
        e, es, q = info[int(r)]; seen[u] = dict(rno=int(r), fin=fin, crs=c_ if np.isfinite(c_) else j + 1., st=t if np.isfinite(t) else np.nan, lane=j, ex=e, est=es[j], m1=q[P[:, 0] == j].sum(), m3=q[(P == j).any(1)].sum())
    for x in runs: x[4] = float(np.mean(sts[x[0]])) if x[0] in sts else np.nan
    F, G = FT.same_day(dict(ex=ex, est=est, rid=D["rid"][i], rno=k[1]), runs, seen)
    if runs and not any(np.isfinite(x[4]) for x in runs): G[4] = .16
    return F, G

def load_tables(first):
    def rd(n, cols=None): x = pd.read_parquet(f"{ROOT}/work/{n}.parquet", columns=cols); return x[x.date >= first]
    return (rd("b_races"), rd("b_boats")), (rd("k_races", ["date", "jcd", "rno", "kimarite"]), rd("k_boats", ["date", "jcd", "rno", "finish_raw", "lane", "ex_time", "course", "st_race"]))

def prepare(day, state=None):
    st = state or FT.State.load(f"{W}/state.npz"); first = (pd.Timestamp(str(st.through)) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"); B, K = load_tables(min(first, day)); stale = advance(st, day, B, K); D = program(day, B); return st, B, K, stale, D

def grades_of(day):
    g = {}
    for fn in (f"{ROOT}/snapshots/live_log/{day}.jsonl", f"{ROOT}/work/live_log.jsonl"):
        try:
            for l in open(fn, encoding="utf-8"):
                if f'"{day}"' in l[:60]: x = json.loads(l); g[(x["jcd"], x["rno"])] = x.get("grade") or g.get((x["jcd"], x["rno"]))
        except (OSError, ValueError): pass
    try:
        s = json.load(open(f"{ROOT}/work/fetch_state.json", encoding="utf-8"))
        if s.get("day") == day:
            for k, v in s["bi"].items(): g[tuple(int(x) for x in k.split("-"))] = (v.get("info") or {}).get("grade")
    except (OSError, ValueError, KeyError): pass
    return g

def judge(M, X, H, B0, thr):
    w = M.rc["w"]; L = w[0] * np.log(np.clip(B0, 3e-6, 1)) + w[1] * X; L = L - L.max(); q = np.exp(L); q /= q.sum(); o = np.argsort(-q, kind="stable")[:13]; conf = float(q[o].sum())
    return q, o, conf, alloc(q[o], H[o], M.rc["a"], M.rc["b"]), {k: bool(conf >= v) for k, v in thr.items()}

def even(q, o, H):
    """記録だけのもう1つの配り方。失敗しても元の記録は残す"""
    try: u = alloc_even(q[o], H[o]); return u if sum(u) == 3600 and min(u) >= 100 else None
    except Exception as e: print("WARN sim56 even", type(e).__name__, str(e)[:100]); return None

def run(now=None, day=None, state=None, model=None, replay=False):
    t0 = time.time(); now = now or dt.datetime.now(JST); day = day or str(now.date()); fn = f"{OUT}/{day}.jsonl"; done = set()
    if os.path.exists(fn) and not replay:
        for l in open(fn, encoding="utf-8"):
            try: x = json.loads(l); done.add((x["jcd"], x["rno"], x["at"]))
            except ValueError: pass
    L = snaps(day); lines = {}
    for s in L: lines.setdefault((s["jcd"], s["rno"]), []).append(s)
    hm = now.strftime("%H:%M"); todo = [v[-1] for k, v in lines.items() if (k[0], k[1], v[-1]["at"]) not in done and (replay or (v[-1].get("deadline") or "99:99") > hm)]
    if not todo: print("sim56 新しいレースなし"); return []
    M = model or Model(); st, B, K, stale, D = prepare(day, state)
    if not len(D["keys"]): print("sim56 番組表なし"); return []
    n = len(D["keys"]); D.update(ex=np.full((n, 6), np.nan), est=np.full((n, 6), np.nan), tilt=np.full((n, 6), np.nan))
    for s in todo:
        i = D["idx"].get((s["jcd"], s["rno"]))
        if i is not None: D["ex"][i], D["est"][i], _, D["tilt"][i] = pre(s)
    F3 = (copy.deepcopy(st) if state is not None else st).feats(D)
    try: results = json.load(open(f"{ROOT}/work/day_results/{day}.json", encoding="utf-8"))
    except (OSError, ValueError): results = {}
    U, ok, bad = inputs(day, D, F3, lines, todo, M, grades_of(day), results, trio_hist(day)); out = []; thr = {k: M.rc["thr"][v] for k, v in M.rc["lines"].items()}; at = now.isoformat(timespec="seconds")
    for s, why in bad: out.append(dict(day=day, jcd=s["jcd"], rno=s["rno"], at=s["at"], deadline=s.get("deadline"), rec=at, skip=why))
    for n, (s, i) in enumerate(ok):
        if time.time() - t0 > LIMIT: print(f"WARN sim56 時間切れ。残り{len(ok) - n}Rは記録しない"); break
        k = (s["jcd"], s["rno"]); r = dict(day=day, jcd=k[0], rno=k[1], at=s["at"], deadline=s.get("deadline"), rec=at); B0, bat, src = base25(day, k)
        if B0 is None: out.append(dict(r, skip="本番25R線の確率が無い")); continue
        key = [D["day"] * 10000 + k[0] * 100 + k[1]]; X, H = M.probs(U[n:n + 1], D["jcd"][i:i + 1], D["rid"][i:i + 1], key, DRAWS); q, o, conf, stk, go = judge(M, X[0], H[0], B0, thr); assert sum(stk) == 3600 and min(stk) >= 100 and np.isfinite(q).all()
        out.append(dict(r, v=M.rc["version"], conf=round(conf, 5), go=go, combos=[COMBO[c] for c in o], stake=stk, stake2=even(q, o, H[0]), base=src, base_at=bat, stale=stale, draws=DRAWS, q=[round(float(v), 5) for v in q]))
    if not replay:
        os.makedirs(OUT, exist_ok=True)
        with open(fn, "a", encoding="utf-8") as f: f.writelines(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in out)
    print(f"sim56 記録 {sum('conf' in x for x in out)}R・見送り {sum('skip' in x for x in out)}R・{time.time() - t0:.1f}秒・前日の成績の遅れ {stale}日", flush=True)
    if not replay and ok and os.path.exists(f"{W}/b/recipe.json"):   # 年越し版も同じ入力で横に記録（失敗しても上の記録はもう書き終わっている）
        try: import sim56b; sim56b.record(sys.modules[__name__], day, U, ok, D, B, K, at, t0, DRAWS // 2, LIMIT + 10)
        except Exception as e: print("WARN sim56b", type(e).__name__, str(e)[:200], flush=True)
    return (out, U, ok, D) if replay else out

if __name__ == "__main__":
    run()
