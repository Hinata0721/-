"""2025年までの「学習に使っていない期間の確率」（c13_oof.py の出力）だけで、レース選び・金額配分を決めて凍結する。
- 二段目（当たる確率の出し直し）と払戻の見込み：期間ごとに「その期間を除いて学んだ」予測で線を決め、最後に全期間で学んだものを保存
- 選ぶ点数：logit(当たる確率) + LAM × log(期待回収率)
- 線：2025年（1〜12月）で1日18Rになる値
- 金額：確率の power 乗（13点に100円ずつ＋残り23口）。power は 2023-07〜2025-12 の回収率で選ぶ
出力：frozen/c13_meta.txt, frozen/c13_frozen.json（ハッシュつき）
使い方：python c13_freeze.py [check]   check：2025年7〜12月を最後に見る確認だけ（保存しない）"""
import os, sys, json, glob, hashlib
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from c13_model import load, KEY
from c13_eval import eligible, score, thr_for
import c13_select as SEL, c13_payout as PAY

D = os.environ["C13_DATA"]
FZ = f"{HERE}/frozen"
PER_DAY = 18.0
POWERS = [3, 4, 5, 6, 8]
LAM = 3.0       # 払戻の見込みの重み（2023-07〜2025-12 の比較で決めた。c13_study.py）
EV_POWER = 5.0  # 期待回収率を出すときの金額の形（比較のときと同じ）


def oof():
    X, R = load()
    Ps, Rs, Xs, per = [], [], [], []
    for f in sorted(glob.glob(f"{D}/oof/P_*.npy")):
        st = os.path.basename(f)[2:12]
        k = pd.read_parquet(f"{D}/oof/keys_{st}.parquet")
        m = R.set_index(KEY).index.isin(k.set_index(KEY).index)
        assert m.sum() == len(k)
        Ps.append(np.load(f).astype(float)); Rs.append(R[m]); Xs.append(X[np.repeat(m, 6)]); per += [st] * len(k)
    P = np.concatenate(Ps); P /= P.sum(1, keepdims=True)
    Rr = pd.concat(Rs).reset_index(drop=True); Xr = pd.concat(Xs).reset_index(drop=True)
    assert Rr.date.max() < pd.Timestamp("2026-01-01")
    return P, Rr, Xr, np.array(per)


def main(check=False):
    P, R, X, per = oof()
    M, o = SEL.meta_X(P, X)
    y = SEL.hit13(P, R, o)
    el = eligible(X, R)
    ok = R.ok.to_numpy()
    periods = sorted(set(per))
    ps = np.take_along_axis(P, o[:, :13], 1)
    # 期間ごとに「その期間を除いて」学んだ二段目・払戻の見込み
    cv = np.zeros(len(P)); od = np.zeros((len(P), 13))
    for p in periods:
        s = per == p
        tr = (~s) & ok & el
        cv[s] = SEL.fit_meta(M[tr], y[tr]).predict(M[s])
        pm, smear = PAY.fit(P[~s], R[~s].reset_index(drop=True), X[np.repeat(~s, 6)].reset_index(drop=True))
        od[s], _ = PAY.predict13(pm, smear, P[s], X[np.repeat(s, 6)].reset_index(drop=True))
    sc = SEL.sel_score(cv, SEL.ev(ps, od, EV_POWER), LAM)
    conf = M.conf13.to_numpy()
    out = {}
    for name, v in (("conf13", conf), ("meta", cv), ("main", sc)):
        T = [0, 0.0, 0.0, 0.0]
        for p in periods:
            s = per == p; days = R.date[s].nunique()
            th = thr_for(v[s & el], days, PER_DAY)
            r = score(P[s], R[s].reset_index(drop=True), (el & (v >= th))[s], ndays=days)
            out[f"{name}|{p}"] = r
            T = [T[0] + r["n"], T[1] + r["hit"] * r["n"], T[2] + r["inv"], T[3] + r["ret"]]
            print(f"{name:7s} {p} 18R/日 的中 {r['hit']:.4f} 回収 {r['roi']:.4f}", flush=True)
        out[f"{name}|total"] = dict(n=T[0], hit=T[1] / T[0], roi=T[3] / T[2])
        print(f"{name:7s} 合計 的中 {T[1] / T[0]:.4f} 回収 {T[3] / T[2]:.4f} (n={T[0]})", flush=True)
    if check:
        return
    # 線：2025年（1〜12月）で1日18R（その期間を除いて学んだ予測で）
    y25 = (R.date >= "2025-01-01").to_numpy()
    days25 = R.date[y25].nunique()
    thr = thr_for(sc[y25 & el], days25, PER_DAY)
    # 金額の power：2023-07〜2025-12 の各期間の線（1日18R）での回収率の合計で選ぶ
    roi = {}
    for pw in POWERS:
        inv = ret = 0.0
        for p in periods:
            s = per == p; days = R.date[s].nunique(); th = thr_for(sc[s & el], days, PER_DAY)
            r = score(P[s], R[s].reset_index(drop=True), (el & (sc >= th))[s], power=pw, ndays=days)
            inv += r["inv"]; ret += r["ret"]
        roi[pw] = ret / inv
    power = max(roi, key=roi.get)
    print("power ごとの回収率", {k: round(v, 4) for k, v in roi.items()}, "→", power)
    # 保存（二段目・払戻の見込みは全期間で学び直す）
    os.makedirs(FZ, exist_ok=True)
    tr = ok & el
    SEL.fit_meta(M[tr], y[tr]).save_model(f"{FZ}/c13_meta.txt")
    pm, smear = PAY.fit(P, R, X)
    pm.save_model(f"{FZ}/c13_payout.txt")
    files = ["c13_meta.txt", "c13_payout.txt"]
    code = ["c13_parse.py", "c13_feat.py", "c13_rating.py", "c13_model.py", "c13_select.py", "c13_payout.py", "c13_eval.py",
            "c13_train.json", "c13_final.py", "c13_freeze.py", "c13_score2026.py"]
    import shutil
    for c in code: shutil.copy(f"{HERE}/{c}", f"{FZ}/{c}")
    cfg = dict(version="claude13-v1", made="2026-12-13",
               note="2025-12-31 までのデータだけで決めた設定。2026年は c13_score2026.py で1回だけ採点する",
               N=13, budget=3600, max_wind=4, power=power, ev_power=EV_POWER, lam=LAM, thr=thr, per_day_target=PER_DAY,
               seeds=json.load(open(f"{HERE}/c13_train.json"))["seeds"],
               meta_file="c13_meta.txt", payout_file="c13_payout.txt", payout_smear=smear,
               select="点数 = logit(二段目の当たる確率) + lam × log(払戻の見込み×確率で出した13点の期待回収率)。点数が thr 以上で買う",
               thr_from="2025-01〜12 で、その半期を除いて学んだ二段目・払戻の見込みで1日18Rになる値",
               power_from={str(k): v for k, v in roi.items()},
               oof_2023h2_2025h2=out)
    cfg["hashes"] = {f: hashlib.sha256(open(f"{FZ}/{f}", "rb").read()).hexdigest() for f in files + code}
    json.dump(cfg, open(f"{FZ}/c13_frozen.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("凍結しました", FZ, "thr", thr, "power", power)


if __name__ == "__main__":
    main(check=len(sys.argv) > 1 and sys.argv[1] == "check")
