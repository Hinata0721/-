"""混ぜた形（mixmodel.py）を本番に入れる前の確認（2026-12-04）。手で動かす：python src/scripts/mix_check.py <学習結果のフォルダ>

学習結果のフォルダ：big_model2.py（SAVE_MODEL=1）の出力をまとめたもの（preds_nn_emb_p*.npz・preds_gbm_rate_p*.npz と work/mix の重み）。
確かめること：
  1. 本番の計算（numpy のニューラルネット・保存した LightGBM・本番の強さの点数）で、学習時に保存した予想と同じ確率が出るか
     （検証期間と最終テストからレースを選んで比べる）
  2. 本番の強さの点数（その日より前の全レースから計算）が、学習時の値と同じか
"""
import json, os, sys, glob
import numpy as np, pandas as pd
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import mixmodel as MX, features as F

def main(res_dir, n_days=12, seed=0):
    M = MX.load()
    full = pd.read_parquet(f"{ROOT}/work/features.parquet")
    rows, _ = MX.rating_loop(full[full.date <= "2026-11-30"], want_rows=True)
    key = ["date", "jcd", "rno"]
    df = full[(full.date >= "2025-07-01") & (full.date <= "2026-11-30")]
    ok = (df.groupby(key)["lane"].transform("size") == 6) & (df.groupby(key)["ex_time"].transform("count") == 6)
    df = df[ok].merge(rows, on=key + ["lane"], how="left").sort_values(key + ["lane"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    days = sorted(df.date.unique()); pick = sorted(rng.choice(days, n_days, replace=False))
    kr, kb, br, bb = F.load()
    # 学習時の予想（30回・9回の平均。保存は float16）
    def avg(pat):
        L = None; idx = None
        for p in sorted(glob.glob(f"{res_dir}/{pat}")):
            z = np.load(p); l = np.log(np.clip(z["C"].astype(np.float64), 1e-12, 1))
            k3 = pd.DataFrame(dict(date=pd.to_datetime(z["date"].astype(str)), jcd=z["jcd"].astype(int), rno=z["rno"].astype(int)))
            if idx is None: idx = k3; L = [l]
            else: assert (idx.values == k3.values).all(); L.append(l)
        return idx, L
    idx_n, Ln = avg("preds_nn_emb_p*.npz"); idx_g, Lg = avg("preds_gbm_rate_p*.npz")
    assert (idx_n.values == idx_g.values).all()
    print(f"学習時の予想：NN {len(Ln)}組・LightGBM {len(Lg)}組・{len(idx_n)}R")
    Sn = np.mean(Ln, 0); Sg = np.mean(Lg, 0)
    Cn_t = np.exp(Sn); Cn_t /= Cn_t.sum(1, keepdims=True); Cg_t = np.exp(Sg); Cg_t /= Cg_t.sum(1, keepdims=True)
    S = 0.5 * np.log(np.clip(Cn_t, 1e-9, 1)) + 0.5 * np.log(np.clip(Cg_t, 1e-9, 1)); S -= S.max(1, keepdims=True)
    Ct = np.exp(S); Ct /= Ct.sum(1, keepdims=True)
    pos = {k: n for n, k in enumerate(zip(idx_n.date, idx_n.jcd, idx_n.rno))}
    rep = dict(days=[str(d)[:10] for d in pick], races=0)
    worst = dict(rate=0, nn=0, gbm=0, mix=0, top12_same=0, conf_diff=0)
    for d in pick:
        g = df[df.date == d]
        # 本番と同じ：その日より前の全レースから点数を計算して付ける
        st = MX.rating_state(kb, bb, pd.Timestamp(d), cache="/tmp/mix_check_rs.npz")
        g2 = MX.add_rating_feats(g.drop(columns=MX.RATE[:4]), st)
        worst["rate"] = max(worst["rate"], float(np.abs(g2[MX.RATE[:4]].values - g[MX.RATE[:4]].values).max()))
        g2 = MX.flags(g2)
        Wm, Cm, pr = MX.predict(g2, M, parts=True)
        ks = list(zip(g2.date.values[::6], g2.jcd.values[::6], g2.rno.values[::6]))
        ii = np.array([pos[(pd.Timestamp(a), int(b), int(c))] for a, b, c in ks])
        rel = lambda A, B: float(np.abs(A - B).max())
        worst["nn"] = max(worst["nn"], rel(pr["Cn"], Cn_t[ii])); worst["gbm"] = max(worst["gbm"], rel(pr["Cg"], Cg_t[ii]))
        worst["mix"] = max(worst["mix"], rel(Cm, Ct[ii]))
        o1 = np.sort(np.argsort(-Cm, 1)[:, :12], 1); o2 = np.sort(np.argsort(-Ct[ii], 1)[:, :12], 1)
        worst["top12_same"] += int((o1 == o2).all(1).sum())
        worst["conf_diff"] = max(worst["conf_diff"], float(np.abs(np.sort(Cm, 1)[:, -12:].sum(1) - np.sort(Ct[ii], 1)[:, -12:].sum(1)).max()))
        rep["races"] += len(ii)
    rep.update(worst)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return rep

if __name__ == "__main__":
    main(sys.argv[1])
