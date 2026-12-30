"""シミュレーション入り新モデル（sim56）の入力づくり。学習の時と同じ計算を1日ずつ進める（numpy だけ）。
State.feats(day) はその日の朝までの情報だけで特徴を出し、State.update(day) はその日が終わってから状態を進める。"""
import itertools, json, warnings
import numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning)
P = np.array(list(itertools.permutations(range(6), 3)))
BASE0 = np.array([.55, .14, .12, .10, .06, .03]); LBIAS = np.log(np.array([.5, .14, .12, .1, .06, .03]))
PRIOR = np.column_stack([np.log(BASE0), np.zeros(6)]); PTS = np.array([0, 10, 8, 6, 4, 2, 1, 0])

def odds_q(O):
    """締切オッズ (n,120) → 人気の確率。115通り未満しか無いレースは NaN"""
    O = np.asarray(O, float); good = (O > 0).sum(1) >= 115
    Q = np.where(O > 0, 1 / np.maximum(O, 1), 0.0); Q[~good] = np.nan; Q = Q / Q.sum(1, keepdims=True); Q = Q ** 1.06
    return Q / Q.sum(1, keepdims=True)

class Tab:
    def __init__(s, n, f, hl, pr): s.v = np.zeros((n, f)); s.c = np.zeros((n, f)); s.t = np.zeros(n); s.hl = hl; s.pr = pr
    def get(s, k, d):
        w = 2.0 ** (-(d - s.t[k]) / s.hl); w = w[..., None]; c = s.c[k] * w; return s.v[k] * w / (c + s.pr), c
    def add(s, k, d, x):
        k = k.ravel(); x = x.reshape(len(k), -1); u = np.unique(k); w = (2.0 ** (-(d - s.t[u]) / s.hl))[:, None]; s.v[u] *= w; s.c[u] *= w; s.t[u] = d
        g = np.isfinite(x); np.add.at(s.v, k, np.where(g, x, 0)); np.add.at(s.c, k, g.astype(float))

TABS = dict(VL=(150, 5, 120, 30), RL=(10000, 11, 300, 8), RM=(10000, 11, 100, 5), RS=(10000, 11, 35, 3), RC=(60000, 6, 400, 6), RV=(250000, 6, 3.0, 1.0), MO=(25000, 6, 25, 6))
ARR = dict(el=(10000, 2), en=(10000,), eml=(25000, 2), emn=(25000,), emt=(25000,), ths=(10000,), thf=(10000,), thm=(25000,), thmt=(25000,), last=(10000,),
           R6=(10000, 6, 6), RD=(10000, 6), M5=(25000, 5, 3), MD=(25000, 5), TS=(10000, 6), TT=(10000,), TL=(10000, 4), VT=(25, 5), A=(10000, 8), AT=(10000,), B=(25000, 4), BT=(25000,))
NEG = ("RD", "MD", "AT", "BT")

class State:
    def __init__(s):
        s.T = {k: Tab(*v) for k, v in TABS.items()}; s.a = {k: np.full(v, -999. if k in NEG else 0.) for k, v in ARR.items()}; s.SP = {}; s.through = 0
    # ---- 保存と読み込み（使われている行だけ）
    def save(s, fn):
        o = {}
        def put(n, x, fill):
            r = np.where((x.reshape(len(x), -1) != fill).any(1))[0]; o[n + "__i"] = r.astype(np.int32); o[n + "__v"] = x[r].astype(np.float32)
        for k, t in s.T.items(): put(k + ".v", t.v, 0); put(k + ".c", t.c, 0); put(k + ".t", t.t, 0)
        for k, x in s.a.items(): put("a." + k, x, -999. if k in NEG else 0.)
        sp = {str(j): dict(d=int(v["d"]), n=int(v["n"]), t={str(u): [None if z != z else float(z) for z in t] for u, t in v["t"].items()}) for j, v in s.SP.items()}
        np.savez_compressed(fn, through=s.through, sp=json.dumps(sp), **o)
    @classmethod
    def load(cls, fn):
        s = cls(); z = np.load(fn, allow_pickle=False); s.through = int(z["through"])
        def get(n, x): x[z[n + "__i"]] = z[n + "__v"]
        for k, t in s.T.items(): get(k + ".v", t.v); get(k + ".c", t.c); get(k + ".t", t.t)
        for k, x in s.a.items(): get("a." + k, x)
        for j, v in json.loads(str(z["sp"])).items(): s.SP[int(j)] = dict(d=v["d"], n=v["n"], t={int(u): [np.nan if q is None else q for q in t] for u, t in v["t"].items()})
        return s
    # ---- 朝の時点の特徴
    def feats(s, D):
        d, r, j, mot = D["ord"], D["rid"], D["jcd"], D["mot"]; n = len(j); T = s.T; a = s.a; L = np.tile(np.arange(6), (n, 1)); mk = j[:, None] * 1000 + mot
        vk = (j[:, None] - 1) * 6 + L; vl, vc = T["VL"].get(vk, d); s._vl, s._vc = vl, vc
        x1, c1 = T["RL"].get(r, d); xm, _ = T["RM"].get(r, d); x2, c2 = T["RS"].get(r, d); x3, c3 = T["RC"].get(r * 6 + L, d); x4, c4 = T["RV"].get(r * 25 + j[:, None], d); x5, c5 = T["MO"].get(mk, d); s._x1 = x1
        mv = 2.0 ** (-(d - a["emt"][mk]) / 60.); s._mv = mv
        S2 = np.concatenate([x1, np.log1p(c1[..., 4:5]), x2, np.log1p(c2[..., 4:5]), x3, np.log1p(c3[..., 2:3]), x4, np.log1p(c4[..., 2:3]), x5, np.log1p(c5[..., 2:3]), vl, a["el"][r], np.log1p(a["en"][r])[..., None],
                             a["eml"][mk] * mv[..., None], np.log1p(a["emn"][mk] * mv)[..., None], np.log1p(np.minimum(d - a["last"][r], 400))[..., None], xm, a["ths"][r][..., None], a["thf"][r][..., None],
                             (a["thm"][mk] * 2.0 ** (-(d - a["thmt"][mk]) / 90.))[..., None]], 2)
        w = (2.0 ** (-(d - a["TT"][r]) / 400.))[..., None]; x = a["TS"][r] * w; y = a["TL"][r] * w; out = x[..., 1:4].sum(-1, keepdims=True); VT = a["VT"]
        S4 = np.concatenate([x[..., 1:4] / (out + 3), x[..., :1] / (x[..., 5:] + 3), out / (x[..., 5:] + 10), y[..., :3] / (y[..., 3:] + 4), np.log1p(y[..., 3:]), VT[j][:, None, :].repeat(6, 1) / np.maximum(VT[j].sum(1), 1)[:, None, None],
                             a["R6"][r].reshape(n, 6, 36), np.log1p(np.clip(d - a["RD"][r], 0, 200)) / 5, a["M5"][mk].reshape(n, 6, 15), np.log1p(np.clip(d - a["MD"][mk], 0, 60)) / 4], 2)
        return S2, S4, s._feats5(D, mk)
    def _feats5(s, D, mk):
        d, r, j = D["ord"], D["rid"], D["jcd"]; n = len(j); a = s.a; exd, es, tilt = exd_of(D["ex"]), D["est"], D["tilt"]; es = np.where(np.abs(es) < .6999, es, np.nan); pre = np.array(["予選" in x for x in D["sub"]]); O = np.full((n, 6, 16), np.nan, np.float32)
        dec = lambda T, TT, k, hl: T[k] * (2.0 ** (-(d - TT[k]) / hl))[..., None]
        x = dec(a["A"], a["AT"], r, 200); y = dec(a["B"], a["BT"], mk, 45); ae = x[..., 0] / (x[..., 1] + 4); as_ = (x[..., 2] + .12 * 6) / (x[..., 3] + 6); sg = np.sqrt(np.maximum((x[..., 7] + .004 * 6) / (x[..., 5] + 6), 1e-5)); mr = (x[..., 4] + .16 * 6) / (x[..., 5] + 6); me = y[..., 0] / (y[..., 1] + 4); s._mr = mr
        O[:, :, 0] = exd - ae; O[:, :, 1] = exd - me; O[:, :, 2] = es - as_; O[:, :, 3] = ae; O[:, :, 4] = sg; O[:, :, 5] = mr
        for jj in np.unique(j):
            i = np.where(j == jj)[0]; S = s.SP.get(int(jj))
            if S is None or d - S["d"] > 2 or np.nanmin(D["dayno"][i]) == 1: S = s.SP[int(jj)] = dict(d=d, n=0, t={})
            S["n"] += 1; T = S["t"]; v = np.array(sorted([T[u][0] / T[u][1] for u in T if T[u][1] > 0], reverse=True)); bd = v[min(17, len(v) - 1)] if len(v) >= 12 else np.nan; cs = np.bincount(r[i].ravel(), minlength=10000)
            for m in i:
                for l in range(6):
                    u = int(r[m, l]); t = T.get(u)
                    if t is None or t[1] == 0: O[m, l, 6] = 0; continue
                    z = t[0] / t[1]; O[m, l, 6] = t[1]; O[m, l, 7] = z; O[m, l, 8] = (v > z).sum() / max(len(v), 1); O[m, l, 9] = z - bd; k = cs[u]
                    O[m, l, 10] = np.clip((bd * (t[1] + k) - t[0]) / k, -5, 15) if (bd == bd and pre[m]) else np.nan
                    if t[3]: O[m, l, 11] = exd[m, l] - t[2] / t[3]; O[m, l, 12] = t[2] / t[3]
                    if t[5]: O[m, l, 13] = t[4] / t[5]
                    O[m, l, 14] = t[6] - (tilt[m, l] if np.isfinite(tilt[m, l]) else 0) if t[6] == t[6] else np.nan
                O[m, :, 15] = S["n"]
        return O
    # ---- その日が終わってから
    def update(s, D):
        """feats(D) を呼んだ直後に呼ぶ（同じ日の全レース）"""
        d, r, j, mot = D["ord"], D["rid"], D["jcd"], D["mot"]; n = len(j); a = s.a; T = s.T; L = np.tile(np.arange(6), (n, 1)); mk = j[:, None] * 1000 + mot; fin, crs, st, q, tech, rno = D["fin"], D["crs"], D["st"], D["q"], D["tech"], D["rno"]
        vl, vc, x1, mv = s._vl, s._vc, s._x1, s._mv; ok = np.isfinite(q[:, 0]); q0 = np.nan_to_num(q)
        M = np.zeros((n, 6, 3)); 
        for t in range(3):
            for i in range(6): M[:, i, t] = q0[:, P[:, t] == i].sum(1)
        M[~ok] = np.nan; p1 = np.clip(M[:, :, 0], 1e-4, 1); p3 = np.clip(M.sum(2), 1e-3, 1 - 1e-3); l1 = np.log(p1); l3 = np.log(p3 / (1 - p3))
        win = np.where(fin <= 6, fin == 1, np.where(np.isfinite(fin), 0., np.nan)); t3 = np.where(np.isfinite(fin), (fin <= 3).astype(float), np.nan)
        exd = exd_of(D["ex"]); exd2 = np.where(np.abs(exd) < .6, exd, np.nan)
        vb = np.where(vc[..., :2] > 5, vl[..., :2], PRIOR[L][..., :2]); y1 = l1 - vb[..., 0]; y3 = l3 - vb[..., 1]; y1c = y1 - y1.mean(1, keepdims=True); y3c = y3 - y3.mean(1, keepdims=True); sw = win - M[..., 0]; s3 = t3 - M.sum(2)
        vw = np.where(vc[..., 2] > 5, vl[..., 2], BASE0[L]); vt = np.where(vc[..., 3] > 5, vl[..., 3], .5); rw = win - vw; r3 = t3 - vt; stv = np.where(np.abs(st) < .6, st - .15, np.nan); es = np.where(np.abs(D["est"]) < .6, D["est"] - .12, np.nan); cd = crs - L - 1.
        full = np.stack([y1c, y3c, sw, s3, rw, r3, stv, np.abs(stv), exd2, es, cd], 2)
        for k in ("RL", "RM", "RS"): T[k].add(r, d, full)
        T["RC"].add(r * 6 + L, d, np.stack([y1c, y3c, rw, r3, stv, cd], 2)); T["RV"].add(r * 25 + j[:, None], d, np.stack([y1c, y3c, rw, r3, exd2, stv], 2)); has = mot > 0
        if has.any(): T["MO"].add(np.where(has, mk, 0), d, np.stack([y1c - x1[..., 0], y3c - x1[..., 1], rw - x1[..., 4], r3 - x1[..., 5], exd2 - x1[..., 8], np.where(has, 1., np.nan)], 2))
        g = np.isfinite(y1c).all(1); el, en, eml, emn, emt = (a[k] for k in ("el", "en", "eml", "emn", "emt"))
        if g.any():
            rr = r[g]; mm = mk[g]; obs = np.stack([y1c[g], y3c[g]], 2); th = el[rr] + eml[mm] * mv[g][..., None]; e = obs - (th - th.mean(1, keepdims=True))
            kr = np.maximum(.03, 1 / (3 + en[rr]))[..., None]; np.add.at(el, rr.ravel(), (kr * e * .8).reshape(-1, 2)); np.add.at(en, rr.ravel(), 1)
            h = mot[g] > 0; um = np.unique(mm[h]); f = 2.0 ** (-(d - emt[um]) / 60.); eml[um] *= f[:, None]; emn[um] *= f; emt[um] = d
            km = np.maximum(.03, .25 / (4 + emn[mm]))[..., None]; np.add.at(eml, mm[h], (km * e * .6)[h]); np.add.at(emn, mm[h], 1)
        f_ = np.where(np.isfinite(fin), fin, 99); gd = ((f_ == 1).sum(1) == 1) & ((f_ == 2).sum(1) == 1) & ((f_ == 3).sum(1) == 1); thm, thmt = a["thm"], a["thmt"]
        if gd.any():
            rr = r[gd]; mm = mk[gd]; ff = f_[gd]; um = np.unique(mm); thm[um] *= 2.0 ** (-(d - thmt[um]) / 90.); thmt[um] = d
            for th, eta, dec, I in ((a["ths"], .06, 1., rr), (a["thf"], .25, .97, rr), (thm, .08, 1., mm)):
                sc = th[I] + LBIAS; rem = np.ones(I.shape, bool); G = np.zeros(I.shape)
                for ps in (1, 2, 3):
                    z_ = np.where(rem, sc, -1e9); z_ = z_ - z_.max(1, keepdims=True); p_ = np.where(rem, np.exp(z_), 0); p_ /= p_.sum(1, keepdims=True); hh = ff == ps; G += hh - p_; rem &= ~hh
                if dec < 1: th[np.unique(I)] *= dec
                np.add.at(th, I.ravel(), (eta * G).ravel())
        T["VL"].add((j[:, None] - 1) * 6 + L, d, np.stack([l1, l3, win, t3, cd], 2)); a["last"][r] = d
        # --- 決まり手の癖・直近6走・モーター5走
        M1 = np.where(ok[:, None], M[..., 0], BASE0); M3 = np.where(ok[:, None], M.sum(2), .5); hs = np.isfinite(fin); w2 = np.where(hs, fin == 1, np.nan); t32 = np.where(hs, fin <= 3, np.nan); exn = np.where((D["ex"] > 5) & (D["ex"] < 9), D["ex"], np.nan); exd4 = exn - np.nanmean(exn, 1, keepdims=True)
        row = np.nan_to_num(np.stack([w2 - M1, t32 - M3, stv, exd4, (L - 2.5) / 2.5 + 0 * fin, np.where(hs, (np.minimum(fin, 7) - 3.5) / 3, np.nan)], 2)); mrow = np.nan_to_num(np.stack([w2 - M1, t32 - M3, exd4], 2)); VT, TS, TL, TT = a["VT"], a["TS"], a["TL"], a["TT"]
        VT *= .995; tc = np.nan_to_num(tech).astype(int); u = np.unique(r); f = 2.0 ** (-(d - TT[u]) / 400.); TS[u] *= f[:, None]; TL[u] *= f[:, None]; TT[u] = d; wi = fin == 1
        for c in (1, 2, 3, 4, 5): e = tc == c; np.add.at(VT, (j[e], c - 1), 1.); np.add.at(TS, (r[wi & e[:, None]], c - 1), 1.)
        np.add.at(TS, (r[hs], 5), 1.); l0 = hs[:, 0] & (fin[:, 0] != 1)
        for c in (2, 3, 4): e = l0 & (tc == c); np.add.at(TL, (r[e, 0], c - 2), 1.)
        np.add.at(TL, (r[hs[:, 0], 0], 3), 1.); R6, RD, M5, MD = a["R6"], a["RD"], a["M5"], a["MD"]
        for nn in np.unique(rno):
            e = np.where(rno == nn)[0]; h = hs[e]; rr = r[e][h]; R6[rr] = np.roll(R6[rr], 1, 1); R6[rr, 0] = row[e][h]; RD[rr] = np.roll(RD[rr], 1, 1); RD[rr, 0] = d; gg = mk[e][h]; M5[gg] = np.roll(M5[gg], 1, 1); M5[gg, 0] = mrow[e][h]; MD[gg] = np.roll(MD[gg], 1, 1); MD[gg, 0] = d
        # --- 節の得点・いつもの自分
        semi = np.array(["準優" in x for x in D["sub"]]); final = np.array([x.startswith("優勝戦") for x in D["sub"]]); pts = PTS[(np.where(fin <= 6, np.nan_to_num(fin), 0)).astype(int)]; est = np.where(np.abs(D["est"]) < .6999, D["est"], np.nan); st6 = np.where(np.abs(st) < .6, st, np.nan)
        for m in range(n):
            S = s.SP[int(j[m])]; S["d"] = d
            for l in range(6):
                t = S["t"].setdefault(int(r[m, l]), [0, 0, 0, 0, 0, 0, np.nan])
                if np.isfinite(fin[m, l]) and not semi[m] and not final[m]: t[0] += float(pts[m, l]); t[1] += 1
                if np.isfinite(exd4[m, l]): t[2] += float(exd4[m, l]); t[3] += 1
                if np.isfinite(st6[m, l]): t[4] += float(st6[m, l]); t[5] += 1
                t[6] = float(D["tilt"][m, l])
        A, AT, B, BT = a["A"], a["AT"], a["B"], a["BT"]; u = np.unique(r); A[u] *= (2.0 ** (-(d - AT[u]) / 200))[:, None]; AT[u] = d
        w = np.isfinite(exd4); np.add.at(A, (r[w], 0), exd4[w]); np.add.at(A, (r[w], 1), 1.); w = np.isfinite(est); np.add.at(A, (r[w], 2), est[w]); np.add.at(A, (r[w], 3), 1.); w = np.isfinite(st6); np.add.at(A, (r[w], 4), st6[w]); np.add.at(A, (r[w], 5), 1.); np.add.at(A, (r[w], 7), (st6 - s._mr)[w] ** 2)
        u = np.unique(mk); B[u] *= (2.0 ** (-(d - BT[u]) / 45))[:, None]; BT[u] = d; w = np.isfinite(exd4); np.add.at(B, (mk[w], 0), exd4[w]); np.add.at(B, (mk[w], 1), 1.); s.through = D["day"]

def exd_of(ex):
    e = np.where((ex > 5) & (ex < 9), ex, np.nan); return e - np.nanmean(e, 1, keepdims=True)

# ======== 番組表・直前情報・同じ日の走りから入力を組み立てる（学習の data2/data3 と同じ）
STN = [f'RL{i}' for i in range(11)] + ['RLn'] + [f'RS{i}' for i in range(11)] + ['RSn'] + [f'RC{i}' for i in range(6)] + ['RCn'] + [f'RV{i}' for i in range(6)] + ['RVn'] + [f'MO{i}' for i in range(6)] + ['MOn'] + [f'VL{i}' for i in range(5)] + ['EL0', 'EL1', 'ELn', 'EM0', 'EM1', 'EMn', 'gap'] + [f'RM{i}' for i in range(11)] + ['PLs', 'PLf', 'PLm']
BPF = ['cls', 'age', 'wt', 'F', 'Lc', 'ast', 'n1', 'n2', 'n3', 'l1', 'l2', 'l3', 'mno', 'm2', 'm3', 'bno', 'b2', 'b3']
def rel(x): return x - np.nanmean(x, 1, keepdims=True)
def rnk(x): x = np.nan_to_num(x, nan=-1e9); return (x[:, None, :] > x[:, :, None]).sum(2).astype(np.float32)
def gap(x): x = np.nan_to_num(x, nan=-1e9); so = np.sort(x, 1); return np.where(x >= so[:, -1:], x - so[:, -2:-1], x - so[:, -1:]).clip(-50, 50)

def block_u(S, R):
    """R: bp(n,6,18) bv(n,6,6: 進入 展示ST 体重 調整 展示 チルト) wv(n,6: 風速 風向 波 天気 気温 水温) grade dayno dist sub hour month rno"""
    c = {}; f32 = np.float32; bp, bv, wv = R["bp"].astype(f32), R["bv"].astype(f32), R["wv"].astype(f32); S = S.astype(f32)
    def put(n, x): c[n] = np.asarray(x, f32)
    for i, a in enumerate(BPF):
        x = bp[:, :, i].copy()
        if a in ('mno', 'bno'): continue
        if a in ('l1', 'l2', 'l3', 'm2', 'm3', 'b2', 'b3', 'n1', 'n2', 'n3'): x[x <= 0] = np.nan
        if a == 'cls': x = 5 - x
        put(a, x); put(a + '_r', rel(x))
        if a in ('cls', 'n1', 'n2', 'm2', 'ast'): put(a + '_k', rnk(x)); put(a + '_g', gap(x))
    ex = bv[:, :, 4]; put('ex', ex); put('ex_r', rel(ex)); put('ex_k', rnk(-ex)); put('ex_m', ex - ex.min(1, keepdims=True)); put('ex_g', gap(-ex))
    st = np.where(np.abs(bv[:, :, 1]) < 1, bv[:, :, 1], np.nan); put('est', st); put('est_r', rel(st)); put('estF', st < 0); cr = bv[:, :, 0]; put('ecr', cr - np.arange(1, 7)); put('ecr0', cr)
    pc = np.argsort(np.nan_to_num(cr, nan=9), 1); inv = np.argsort(pc, 1); so = np.take_along_axis(st, pc, 1); put('est_in', np.take_along_axis(np.concatenate([np.zeros((len(so), 1)), so[:, 1:] - so[:, :-1]], 1), inv, 1))
    for i, a in ((2, 'wtn'), (3, 'adj'), (5, 'tilt')): put(a, bv[:, :, i]); put(a + '_r', rel(bv[:, :, i]))
    ix = {a: i for i, a in enumerate(STN)}
    for a, i in ix.items():
        x = S[:, :, i]; put(a, x)
        if not a.startswith('VL'): put(a + '_r', rel(x))
    for a in ('EL0', 'EL1', 'PLs'): x = S[:, :, ix[a]]; put(a + '_k', rnk(x)); put(a + '_g', gap(x))
    sm = S[:, :, ix['EL0']] + S[:, :, ix['EM0']] + S[:, :, ix['VL0']]; put('mk1', sm); put('mk1_r', rel(sm)); put('mk1_k', rnk(sm)); put('mk1_g', gap(sm))
    def ctx(n, x): put(n, np.repeat(np.asarray(x, f32)[:, None], 6, 1))
    wd = wv[:, 1]; ang = (wd - 1) / 16 * 2 * np.pi; w = wv[:, 0]; calm = wd == 17
    ctx('w', w); ctx('wc', np.where(calm, 0, np.cos(ang) * w)); ctx('ws', np.where(calm, 0, np.sin(ang) * w)); ctx('wave', wv[:, 2]); ctx('at', wv[:, 4]); ctx('wt_', wv[:, 5]); ctx('rain', wv[:, 3] == 3); ctx('rno', R["rno"])
    for v in (1, 2, 3, 4, 5): ctx(f'gr{v}', R["grade"] == v)
    sub = R["sub"]; ctx('day', np.where(R["dayno"] == 9, 7, R["dayno"])); ctx('lastday', R["dayno"] == 9); ctx('short', R["dist"] < 1800); ctx('semi', ['準優' in x for x in sub]); ctx('final', ['優勝' in x and '準' not in x for x in sub]); ctx('fixed', ['進入固定' in x for x in sub]); ctx('sen', ['選抜' in x for x in sub])
    ctx('hour', R["hour"]); ctx('mc', np.cos(R["month"] / 6 * np.pi)); ctx('ms', np.sin(R["month"] / 6 * np.pi)); ctx('newmot', (np.nan_to_num(bp[:, :, 13]) <= 0).mean(1)); ctx('mkon', np.isfinite(S[:, :, ix['ELn']]).all(1) & (S[:, :, ix['ELn']] > 0).all(1))
    return c

def norm_u(c, names):
    o = []
    for a, mu, sd in names:
        if a.endswith('_miss'): o.append((~np.isfinite(c[a[:-5]])).astype(np.float16)); continue
        x = c[a]; o.append(np.clip(np.where(~np.isfinite(x), 0, (x - mu) / sd), -5, 5).astype(np.float16))
    return np.stack(o, 2)

def block_3(F, G, H, hok, names):
    """F(n,6,9) 同じ日の前の走り・G(n,6) 場の流れ・H(n,6,26) 着差の履歴"""
    n = len(F); c = {'sd_has': np.isfinite(F[:, :, 0]).astype(float), 'h_has': np.repeat(np.asarray(hok)[:, None], 6, 1).astype(float)}
    for k in range(1, 9): c[f'sd{k}'] = F[:, :, k]
    for k in range(6): c[f'vt{k}'] = np.repeat(G[:, k:k + 1], 6, 1)
    for k in range(26): c[f'h{k}'] = H[:, :, k]; c[f'h{k}_r'] = H[:, :, k] - H[:, :, k].mean(1, keepdims=True)
    return np.stack([(c[a] if a in ('sd_has', 'h_has') else np.clip(np.nan_to_num((c[a] - mu) / sd), -5, 5)).astype(np.float16) for a, mu, sd in names], 2)

def block_45(f4, f5, N):
    kp = N["kp4"]; x = np.clip((f4.astype(np.float32)[:, :, kp] - N["mu4"][kp]) / N["sd4"][kp], -5, 5).astype(np.float16); f5 = f5.astype(np.float32); rr = [0, 1, 2, 4, 5, 7, 9, 10]
    y = np.concatenate([f5, f5[:, :, rr] - np.nanmean(f5[:, :, rr], 1, keepdims=True)], 2); ms = np.isnan(y[:, :, [7, 10]]).astype(np.float16)
    return x, np.concatenate([np.clip(np.nan_to_num((y - N["mu5"]) / N["sd5"]), -5, 5).astype(np.float16), ms], 2)

def same_day(R, runs, seen):
    """1レース分。runs: その場の今日の前のレース [(R番号, 1号艇の勝ち−人気, 2・3号艇, 4〜6号艇, 平均ST, 平均展示)]（2つ前まで）
    seen: 選手番号 → 前の走り dict(rno, fin, crs, st, lane, ex(6), est, m1, m3)"""
    ex, est = R["ex"], R["est"]; F = np.full((6, 9), np.nan, np.float32); G = np.zeros(6, np.float32); ok = [x for x in runs if x[0] <= R["rno"] - 2]
    if ok:
        a = np.array([x[1:] for x in ok], float); G[:] = [len(a) / 12, np.nansum(a[:, 0]), np.nansum(a[:, 1]), np.nansum(a[:, 2]), np.nanmean(a[:, 3]) if np.isfinite(a[:, 3]).any() else 0, np.nanmean(a[:, 4]) - ex.mean()]
    for l in range(6):
        b = seen.get(int(R["rid"][l]))
        if b is None or b["rno"] > R["rno"] - 2: continue
        j, fin = b["lane"], b["fin"]; w = float(fin == 1) if fin <= 6 else 0.; t3 = float(fin <= 3) if np.isfinite(fin) else np.nan
        F[l] = [1, fin if fin <= 6 else 7, w - b["m1"], t3 - b["m3"], b["st"] - .15 if abs(b["st"]) < .6 else np.nan, ex[l] - b["ex"][j], (ex[l] - ex.mean()) - (b["ex"][j] - np.mean(b["ex"])), b["crs"] - j - 1, est[l] - b["est"]]
    return F, G
