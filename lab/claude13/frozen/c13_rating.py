"""強さの点数（レーティング）：着順（1〜3着の並び）を Plackett-Luce で説明する強さを、1日ずつ更新する。
強さ s = 場×コースの基準 + 選手 + 選手×コース帯(1 / 2-3 / 4-6) + モーター（場×番号、交換で0に戻す）
その日のレースの特徴には「前日までの更新を終えた値」だけを使う（当日の結果は翌日の値に入る）。
出力：$C13_DATA/rate.parquet（date,jcd,rno,lane ごと）"""
import itertools, os
import numpy as np, pandas as pd

D = os.environ["C13_DATA"]
KEY = ["date", "jcd", "rno"]
CG = np.array([0, 0, 1, 1, 2, 2, 2])  # コース→帯
PERMS = np.array(list(itertools.permutations(range(6), 3)))
LR = dict(r=0.04, rc=0.02, m=0.04, b=0.002)  # 2024年の当てはまりで選んだ（2025年以降は見ていない）
L2 = 0.0005


def renewals(bb):
    """場ごとのモーター交換日：番組表でモーター2連率0.00の艇が半分以上になった最初の日"""
    f = bb.assign(z=(bb.motor_2 <= 0)).groupby(["jcd", "date"]).z.mean().reset_index().sort_values(["jcd", "date"])
    out = set()
    for j, g in f.groupby("jcd"):
        prev = 0.0
        for d, z in zip(g.date, g.z):
            if z >= 0.5 and prev < 0.5: out.add((j, d))
            prev = z
    return out


def pl_top3(s):
    """s:(n,6) → 120通りの確率 (n,120) と各艇の1着確率・3着内確率"""
    e = np.exp(s - s.max(1, keepdims=True))
    a, b, c = PERMS[:, 0], PERMS[:, 1], PERMS[:, 2]
    tot = e.sum(1, keepdims=True)
    p = e[:, a] / tot * e[:, b] / (tot - e[:, a]) * e[:, c] / (tot - e[:, a] - e[:, b])
    p1 = e / tot
    t3 = np.zeros_like(e)
    for k in range(3):
        np.add.at(t3.T, PERMS[:, k], p.T)
    return p, p1, t3


def build():
    kb = pd.read_parquet(f"{D}/k_boats.parquet"); kb["date"] = pd.to_datetime(kb.date)
    bb = pd.read_parquet(f"{D}/b_boats.parquet"); bb["date"] = pd.to_datetime(bb.date)
    X = pd.read_parquet(f"{D}/feat.parquet", columns=KEY + ["lane", "toban", "c"])
    X = X.merge(bb[KEY + ["lane", "motor", "motor_2"]], on=KEY + ["lane"], how="left")
    ren = renewals(bb)
    # 結果側：6艇の並びにそろえる
    kb = kb[~kb.finish_raw.astype(str).str.startswith("K")].copy()
    kb["course"] = kb.course.fillna(kb.lane).astype(int)
    kb["fin"] = kb.finish.fillna(9).astype(int)
    kb["motor"] = kb.motor_no.fillna(0).astype(int)
    th_r = np.zeros(10000); th_rc = np.zeros((10000, 3)); mu = np.zeros((25, 200)); n_r = np.zeros(10000)
    base = np.zeros((25, 7)); base[:, 1:] = np.log([.55, .14, .12, .10, .06, .03])
    kdays = {d: g for d, g in kb.groupby("date")}
    xdays = {d: g for d, g in X.groupby("date")}
    out = []
    for d in sorted(set(kdays) | set(xdays)):
        for (j, dd) in [k for k in ren if k[1] == d]:
            mu[j] = 0.0
        if d in xdays:  # 予想側：前日までの状態で
            g = xdays[d]
            t = g.toban.to_numpy(); c = g.c.to_numpy(); j = g.jcd.to_numpy(); m = g.motor.fillna(0).astype(int).to_numpy()
            mnew = (g.motor_2.fillna(0) <= 0).to_numpy()
            mm = np.where(mnew, 0.0, mu[j, np.clip(m, 0, 199)])
            s = base[j, c] + th_r[t] + th_rc[t, CG[c]] + mm
            out.append(pd.DataFrame(dict(date=g.date.to_numpy(), jcd=j, rno=g.rno.to_numpy(), lane=g.lane.to_numpy(),
                                         rt_r=th_r[t], rt_rc=th_rc[t, CG[c]], rt_m=mm, rt_n=n_r[t], rt_s=s)))
        if d in kdays:  # 結果で更新（その日の分をまとめて）
            g = kdays[d]
            gid = g.groupby(["jcd", "rno"]).ngroup().to_numpy(); nr = gid.max() + 1
            pos = g.groupby(["jcd", "rno"]).cumcount().to_numpy()
            ok = pos < 6; gid, pos = gid[ok], pos[ok]; g = g[ok]
            T = np.zeros((nr, 6), int); C = np.ones((nr, 6), int); J = np.zeros((nr, 6), int); M = np.zeros((nr, 6), int)
            FIN = np.full((nr, 6), 9); V = np.zeros((nr, 6), bool)
            T[gid, pos] = g.toban; C[gid, pos] = g.course.clip(1, 6); J[gid, pos] = g.jcd; M[gid, pos] = g.motor.clip(0, 199)
            FIN[gid, pos] = g.fin; V[gid, pos] = True
            s = base[J, C] + th_r[T] + th_rc[T, CG[C]] + mu[J, M]
            s = np.where(V, s, -50.0)
            grad = np.zeros((nr, 6)); alive = V.copy()
            for k in (1, 2, 3):
                won = (FIN == k) & V
                has = won.any(1)
                e = np.where(alive, np.exp(s - s.max(1, keepdims=True)), 0.0)
                p = e / np.maximum(e.sum(1, keepdims=True), 1e-12)
                grad += np.where(has[:, None], won - p, 0.0)
                alive &= ~won
            grad = np.where(V, grad, 0.0)
            np.add.at(th_r, T[V], LR["r"] * grad[V]); th_r[np.unique(T[V])] *= (1 - L2)
            np.add.at(th_rc, (T[V], CG[C[V]]), LR["rc"] * grad[V])
            np.add.at(mu, (J[V], M[V]), LR["m"] * grad[V])
            np.add.at(base, (J[V], C[V]), LR["b"] * grad[V])
            np.add.at(n_r, T[V], 1)
    R = pd.concat(out, ignore_index=True)
    R = R.sort_values(KEY + ["lane"]).reset_index(drop=True)
    s = R.rt_s.to_numpy().reshape(-1, 6)
    p, p1, t3 = pl_top3(s)
    R["rt_p1"] = p1.ravel(); R["rt_t3"] = t3.ravel()
    R["rt_s_dev"] = (s - s.mean(1, keepdims=True)).ravel()
    R["rt_r_dev"] = (R.rt_r.to_numpy().reshape(-1, 6) - R.rt_r.to_numpy().reshape(-1, 6).mean(1, keepdims=True)).ravel()
    R.to_parquet(f"{D}/rate.parquet")
    print(R.shape, R.describe().T[["mean", "std"]])


if __name__ == "__main__":
    build()
