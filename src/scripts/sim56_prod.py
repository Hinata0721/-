"""新モデル（sim56）を本番の予想として使うための入口（engine_config の switch4 の prod56。2027-01-02〜）。
predict.py がレースごとの判定の中から呼ぶ。記録だけの sim56.py・sim56b.py と同じ入力・同じ網・同じ乱数を使うので、同じ材料なら横の記録と同じ答えになる。

- 土台は本番の25R線の120通り（predict.py が計算した CS）。それに流れのシミュレーションの確率を、work/sim56/(b/)recipe.json の重みで合わせる。
- 自信度（上位13点の確率の合計）が line の線以上なら買う。金額は stake="even"（戻りの差を小さくする配り方）か "tilt"。1R 3,600円・各100円以上。当日のオッズは使わない。
- 失敗したら例外を投げる → predict.py はそのレースを今までの25R線のまま判定する（ほかのレース・サイトは止まらない）。
  材料の準備で失敗・時間切れ（LIMIT 秒）なら、その回は全部のレースが25R線になる。
戻すとき：engine_config.json から "switch4" を消す（次の更新から25R線に戻る）"""
import json, os, time
import numpy as np
import sim56 as S

LIMIT = float(os.environ.get("SIM56_PROD_LIMIT", "45"))   # この回で新モデルに使ってよい秒数（準備を含む）

class Prod:
    def __init__(s, day, conf):
        t0 = time.time(); s.used = 0.0; s.day = str(day)[:10]; s.conf = conf; s.ver = conf.get("model", "v4"); s.err = None; s.by = {}
        if s.ver not in ("v3", "v4"): raise ValueError("prod56.model は v3 か v4")
        if conf.get("stake", "even") not in ("even", "tilt"): raise ValueError("prod56.stake は even か tilt")
        lines = {}
        for x in S.snaps(s.day): lines.setdefault((int(x["jcd"]), int(x["rno"])), []).append(x)
        s.M3 = S.Model(); st, B, K, s.stale, s.D = S.prepare(s.day); D = s.D
        if s.stale > int(conf.get("max_stale", 2)): raise RuntimeError(f"成績の遅れが{s.stale}日")
        n = len(D["keys"]); D.update(ex=np.full((n, 6), np.nan), est=np.full((n, 6), np.nan), tilt=np.full((n, 6), np.nan)); todo = [v[-1] for v in lines.values()]
        for x in todo:
            i = D["idx"].get((x["jcd"], x["rno"]))
            if i is not None: D["ex"][i], D["est"][i], _, D["tilt"][i] = S.pre(x)
        F3 = st.feats(D)
        try: results = json.load(open(f"{S.ROOT}/work/day_results/{s.day}.json", encoding="utf-8"))
        except (OSError, ValueError): results = {}
        want = conf.get("_keys"); todo = [x for x in todo if want is None or (x["jcd"], x["rno"]) in want]   # 判定するレースだけ（前のレースの流れは lines から読む）
        s.U, s.ok, bad = S.inputs(s.day, D, F3, lines, todo, s.M3, S.grades_of(s.day), results, S.trio_hist(s.day)); s.by = {(x["jcd"], x["rno"]): n for n, (x, _) in enumerate(s.ok)}; s.bad = {(x["jcd"], x["rno"]): w for x, w in bad}
        if s.ver == "v4":
            import sim56b as B4; s.M = B4.Model(); s.rt = B4.advance(B4.SH.Recent.load(f"{B4.W}/recent.npz"), s.day, S, B, K); s.draws = S.DRAWS // 2
        else: s.M = s.M3; s.rt = None; s.draws = S.DRAWS
        s.used = time.time() - t0; rc = s.M.rc; s.thr = float(rc["thr"][rc["lines"][conf.get("line", "30R")]])

    def race(s, key, base):
        """1レースの判定。base＝25R線の120通り（FT.P の順＝predict の PERMS の順）。戻り値：q（120通り）・13点の並び・自信度・線・金額"""
        key = (int(key[0]), int(key[1]))
        if s.used > LIMIT: raise TimeoutError("新モデルの時間切れ")
        if key in s.bad: raise RuntimeError(s.bad[key])
        if key not in s.by: raise RuntimeError("直前情報の保存が無い")
        t1 = time.time(); n = s.by[key]; i = s.ok[n][1]; D = s.D; b = np.round(np.asarray(base, float), 5)   # 横の記録と同じ5桁の土台
        if b.shape != (120,) or not np.isfinite(b).all() or b.sum() <= 0: raise RuntimeError("土台の確率がおかしい")
        a = (s.U[n:n + 1], D["jcd"][i:i + 1], D["rid"][i:i + 1], [D["day"] * 10000 + key[0] * 100 + key[1]]); X, H = s.M.probs(*a, s.rt.get(D, i), s.draws) if s.ver == "v4" else s.M.probs(*a, s.draws)
        q, o, conf, stk, _ = S.judge(s.M, X[0], H[0], b, {})
        if s.conf.get("stake", "even") == "even": stk = S.even(q, o, H[0])
        s.used += time.time() - t1
        if not (np.isfinite(q).all() and abs(q.sum() - 1) < 1e-6 and len(set(int(v) for v in o)) == 13 and stk and len(stk) == 13 and sum(stk) == 3600 and min(stk) >= 100): raise RuntimeError("新モデルの答えがおかしい")
        return dict(q=q, order=[int(v) for v in o], conf=conf, thr=s.thr, stake=[int(v) for v in stk], engine=s.ver)
