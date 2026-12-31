"""年越し版（sim56-2）を、sim56 と同じ回・同じ入力で横に記録する。表示・購入・本番の判定・金額には一切使わない。
sim56.py が自分の記録を書き終わったあとに呼ぶ。ここで失敗しても sim56 の記録・本番・サイトには影響しない。
違うところ：①学習を2026年12月まで ②出遅れの偏りを持つスタート ③選手の直近24走・モーターの直近12走を1走ずつ見る網が1本 ④実戦の時刻に無い値（周回短縮・雨）を学習からも外した
記録：snapshots/sim56/b/日付.jsonl"""
import json, os, time
import numpy as np, pandas as pd
import sim56_feat as FT, sim56_hist as SH, sim56_net as NT
ROOT = os.environ.get("YOSO_ROOT", os.getcwd()); W = f"{ROOT}/work/sim56/b"; OUT = f"{ROOT}/snapshots/sim56/b"

class Model:
    def __init__(s):
        s.rc = json.load(open(f"{W}/recipe.json", encoding="utf-8")); s.nets = {n: NT.load(f"{W}/net_{n}.npz") for n in [x[0] for x in s.rc["nets"]] + ["q1", "q2"]}
    def probs(s, U, j, tb, keys, hs, draws):
        X = sum(NT.sim_lp(s.nets[n], U[:, :, :f], j, tb, keys, draws, seed=sd, hs=[hs]) for n, f, sd in s.rc["nets"]) / len(s.rc["nets"]); H = (NT.net_lp(s.nets["q1"], U[:, :, :234], j, tb) + NT.net_lp(s.nets["q2"], U[:, :, :234], j, tb)) / 2; H = np.exp(H - H.max(1, keepdims=True)); return X, H / H.sum(1, keepdims=True)

def advance(rt, day, S6, B, K):
    """直近走の表を前日まで進める（前日の成績がまだ無い時はその手前で止める）"""
    d = pd.Timestamp(str(rt.through)) + pd.Timedelta(days=1); end = pd.Timestamp(day)
    while d < end:
        x = d.strftime("%Y-%m-%d"); D = S6.past_day(x, B, K)
        if len(D["keys"]):
            if not D["has_k"]: break
            wind = np.full(len(D["keys"]), np.nan)
            for s in S6.snaps(x):
                i = D["idx"].get((s["jcd"], s["rno"]))
                if i is not None: wind[i] = S6.num(((s.get("beforeinfo") or {}).get("weather") or {}).get("wind"))
            D["n1"] = D["b"]["nat_win"]; D["wind"] = wind; rt.update(D, FT.P)
        d += pd.Timedelta(days=1)
    return rt

def record(S6, day, U, ok, D, B, K, at, t0, draws, limit, replay=False, recent=None, model=None):
    M = model or Model(); rt = recent or advance(SH.Recent.load(f"{W}/recent.npz"), day, S6, B, K); thr = {k: M.rc["thr"][v] for k, v in M.rc["lines"].items()}; out = []
    for n, (s, i) in enumerate(ok):
        if time.time() - t0 > limit: print(f"WARN sim56b 時間切れ。残り{len(ok) - n}R"); break
        k = (s["jcd"], s["rno"]); B0, bat, src = S6.base25(day, k)
        if B0 is None: continue
        X, H = M.probs(U[n:n + 1], D["jcd"][i:i + 1], D["rid"][i:i + 1], [D["day"] * 10000 + k[0] * 100 + k[1]], rt.get(D, i), draws); q, o, conf, stk, go = S6.judge(M, X[0], H[0], B0, thr); assert sum(stk) == 3600 and min(stk) >= 100 and np.isfinite(q).all()
        out.append(dict(day=day, jcd=k[0], rno=k[1], at=s["at"], deadline=s.get("deadline"), rec=at, v=M.rc["version"], conf=round(conf, 5), go=go, combos=[S6.COMBO[c] for c in o], stake=stk, stake2=S6.even(q, o, H[0]), base=src, base_at=bat, recent=rt.through, draws=draws, q=[round(float(v), 5) for v in q]))
    if not replay and out:
        os.makedirs(OUT, exist_ok=True)
        with open(f"{OUT}/{day}.jsonl", "a", encoding="utf-8") as f: f.writelines(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in out)
    print(f"sim56b 記録 {len(out)}R・{time.time() - t0:.1f}秒まで", flush=True); return out
