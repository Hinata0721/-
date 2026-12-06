"""直前情報（展示ST・展示進入・チルト・部品交換・プロペラ・オッズの動き）が、今の混ぜた形の上に何か足すかの「最初の目安」（2026-12-06、手で動かす）。

  python src/scripts/exhibit_first_read.py

- snapshots/ の締切前で最後の取得（とオッズは最初の取得）から艇ごとの直前情報を作る。
- 同じレースの今の混ぜた形の予想（features.parquet と work/mix、その日より前の点数）を作る。
- 1着の確率に「直前情報 × 係数」を足して直す小さなモデル（係数は数個だけ）を、日ごとに分けた交差検証で当てはめ、
  1着の対数尤度と3連単の対数尤度が良くなるかを、差の平均と標準誤差で出す。本番には何も入れない。
- 結果は reports/exhibit_first_read.json。
"""
import glob, gzip, json, os, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import mixmodel as MX, features as F

def mins(s): h, m = map(int, s.split(":")); return h * 60 + m

def winq(od):
    """3連単オッズから艇ごとの1着の市場確率"""
    q = np.zeros(6)
    for k, v in (od or {}).items():
        try: q[int(k[0]) - 1] += 1.0 / float(v)
        except Exception: pass
    return q / q.sum() if q.sum() > 0 else None

def load_snap():
    out = {}
    for f in sorted(glob.glob(f"{ROOT}/snapshots/*/*/*.jsonl.gz")):
        by = {}
        for line in gzip.open(f, "rt", encoding="utf-8"):
            r = json.loads(line)
            if mins(r["deadline"]) - mins(r["at"]) < 0: continue
            by.setdefault((r["day"], int(r["jcd"]), int(r["rno"])), []).append(r)
        for k, rs in by.items():
            rs.sort(key=lambda r: r["at"]); last = rs[-1]; b = last.get("beforeinfo") or {}
            boats = {int(x): v for x, v in (b.get("boats") or {}).items()}
            st = {int(x): v for x, v in (b.get("st") or {}).items()}
            if len(boats) != 6: continue
            sts = np.array([(st.get(l) or {}).get("st") if (st.get(l) or {}).get("st") is not None else np.nan for l in range(1, 7)], float)
            crs = np.array([(st.get(l) or {}).get("course") or l for l in range(1, 7)], float)
            q0 = winq(rs[0].get("odds3t")); q1 = winq(last.get("odds3t"))
            drift = np.log(np.clip(q1, 1e-4, 1)) - np.log(np.clip(q0, 1e-4, 1)) if (q0 is not None and q1 is not None and len(rs) > 1) else np.zeros(6)
            rank = np.array([1 + np.sum(np.abs(sts[~np.isnan(sts)]) < abs(s)) if not np.isnan(s) else 3.5 for s in sts])
            X = np.column_stack([
                [float(boats[l].get("tilt") or 0) for l in range(1, 7)],
                [float(bool(boats[l].get("parts"))) for l in range(1, 7)],
                [float(bool(boats[l].get("propeller"))) for l in range(1, 7)],
                np.nan_to_num(sts - np.nanmean(sts) if np.isfinite(sts).any() else np.zeros(6)),
                (rank - 3.5) / 2.5,
                (crs != np.arange(1, 7)).astype(float),
                crs - np.arange(1, 7),
                drift])
            out[k] = X
    return out

NAMES = ["チルト", "部品交換", "プロペラ", "展示ST(平均との差)", "展示ST順位", "進入が枠と違う", "進入のずれ", "オッズの動き(1着)"]

def mix_preds(keys):
    M = MX.load(); full = pd.read_parquet(f"{ROOT}/work/features.parquet")
    kr, kb, br, bb = F.load()
    days = sorted({k[0] for k in keys}); res = {}
    for d in days:
        g = full[full.date == pd.Timestamp(d)]
        if not len(g): continue
        ok = (g.groupby(["jcd", "rno"])["lane"].transform("size") == 6) & (g.groupby(["jcd", "rno"])["ex_time"].transform("count") == 6)
        g = g[ok].sort_values(["jcd", "rno", "lane"])
        st = MX.rating_state(kb, bb, pd.Timestamp(d), cache=f"/tmp/efr_rs_{d}.npz")
        g2 = MX.flags(MX.add_rating_feats(g.drop(columns=[c for c in MX.RATE[:4] if c in g]), st))
        W, C = MX.predict(g2, M)
        fin = g2.finish.values.reshape(-1, 6)
        for i, (j, r) in enumerate(zip(g2.jcd.values[::6], g2.rno.values[::6])):
            res[(d, int(j), int(r))] = (W[i], C[i], fin[i])
    return res

COMBOS = [(a, b, c) for a in range(6) for b in range(6) for c in range(6) if len({a, b, c}) == 3]

def main():
    snap = load_snap(); P = mix_preds(list(snap))
    keys = [k for k in snap if k in P and np.isfinite(P[k][2]).all() and set(P[k][2][:6].astype(int)) >= {1, 2, 3}]
    X = np.stack([snap[k] for k in keys]); W = np.stack([P[k][0] for k in keys]); C = np.stack([P[k][1] for k in keys])
    fin = np.stack([P[k][2] for k in keys]).astype(int)
    win = np.argmax(fin == 1, 1)
    tri = np.array([COMBOS.index((int(np.argmax(f == 1)), int(np.argmax(f == 2)), int(np.argmax(f == 3)))) for f in fin])
    days = np.array([k[0] for k in keys]); ud = sorted(set(days))
    mu, sd = X.reshape(-1, X.shape[2]).mean(0), X.reshape(-1, X.shape[2]).std(0) + 1e-9
    Z = (X - mu) / sd; lw = np.log(np.clip(W, 1e-9, 1))
    def nll(b, idx, lam=1.0):
        s = lw[idx] + Z[idx] @ b; s -= s.max(1, keepdims=True)
        return -(s[np.arange(len(idx)), win[idx]] - np.log(np.exp(s).sum(1))).sum() + lam * (b ** 2).sum()
    first = np.array([c[0] for c in COMBOS])
    dw, dt, B = [], [], []
    for d in ud:  # 1日ずつ抜いて当てはめ、抜いた日で比べる
        tr = np.where(days != d)[0]; te = np.where(days == d)[0]
        b = minimize(nll, np.zeros(Z.shape[2]), args=(tr,), method="L-BFGS-B").x; B.append(b)
        s = lw[te] + Z[te] @ b; s -= s.max(1, keepdims=True); p = np.exp(s); p /= p.sum(1, keepdims=True)
        dw += list(np.log(p[np.arange(len(te)), win[te]]) - np.log(np.clip(W[te, win[te]], 1e-9, 1)))
        f = np.exp(Z[te] @ b)[:, first]; C2 = C[te] * f; C2 /= C2.sum(1, keepdims=True)
        dt += list(np.log(np.clip(C2[np.arange(len(te)), tri[te]], 1e-12, 1)) - np.log(np.clip(C[te, tri[te]], 1e-12, 1)))
    dw, dt = np.array(dw), np.array(dt)
    ball = minimize(nll, np.zeros(Z.shape[2]), args=(np.arange(len(keys)),), method="L-BFGS-B").x
    rep = dict(races=len(keys), days=len(ud), first_day=ud[0], last_day=ud[-1],
               win_ll_gain=round(dw.mean(), 4), win_ll_se=round(dw.std() / np.sqrt(len(dw)), 4),
               tri_ll_gain=round(dt.mean(), 4), tri_ll_se=round(dt.std() / np.sqrt(len(dt)), 4),
               coef={n: round(float(v), 3) for n, v in zip(NAMES, ball)},
               note="gain>0 が良くなった。2×se より大きければ偶然ではなさそう。3連単のLLで0.01前後が、1日数Rを動かす大きさの目安")
    os.makedirs(f"{ROOT}/reports", exist_ok=True)
    json.dump(rep, open(f"{ROOT}/reports/exhibit_first_read.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
