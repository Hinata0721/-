"""毎晩の学習し直し（2026-12-02 にユーザーが決定。docs/DATA_SPEC.md「毎晩の学習し直し」）。

- 学習データ：これまでの学習範囲（2022-01-01〜2025-06-30。前には広げない）＋ 2026-12-01 以降のライブ期間の実際の結果。
  検証期間（2025-07〜12）と最終テスト（2026-01〜11）は学習に入れない（比べるための物差しとして残す）。
  予想の記録（参考予想・外れの分析）は使わない。使うのは公式の競走成績だけ。
- 入れ替えの判定：直近28日（評価期間）を学習に入れずに作った新しいモデル（同じ作り方）と今のモデルを、
  評価期間の全レースで比べる。3連単の確率の当てはまり（対数尤度）が良く、自信度の基準を超えたレースの
  的中率と均等回収率がどちらも下がらない時だけ「勝ち」。勝った夜は、評価期間も含めた全データで学習し直したモデルを
  翌日から使う。負けた夜・比べる材料がない夜は今のモデルのまま。
- 結果は毎晩 ops/retrain_nightly.json に残す（refresh の「データをコミット」で保存される）。
- 動くのは定期更新の夜の回だけ：日本時間4:35以降に始まった回で、7:30までに始められる時（朝の予想と
  ワークフローの時間上限に影響しないため）。手動で試すときは --force。
"""
import argparse, datetime as dt, json, os, subprocess, sys, time
import numpy as np, pandas as pd

ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
W = os.path.join(ROOT, "work")
OPS = os.path.join(ROOT, "ops")
LOGF = os.path.join(OPS, "retrain_nightly.json")
JST = dt.timezone(dt.timedelta(hours=9))
TRAIN_FROM, TRAIN_TO = "2022-01-01", "2025-07-01"   # これまでの学習範囲（固定）
VALID_FROM, VALID_TO = "2025-07-01", "2026-01-01"   # 早期終了と自信度の基準に使う（学習に入れない）
NEW_FROM = "2026-12-01"                             # ここから先の新しいレースを学習に足す
EVAL_DAYS = 28
N = 12

def log(*a): print(dt.datetime.now(JST).strftime("%H:%M:%S"), "nightly:", *a, flush=True)

def when_ok(force):
    if force: return True, "手動"
    now = dt.datetime.now(JST)
    se = os.environ.get("START_EPOCH")
    if not se: return False, "定期更新の外（START_EPOCH なし）"
    start = dt.datetime.fromtimestamp(int(se), JST)
    if not (dt.time(4, 35) <= start.time() and now.time() <= dt.time(7, 30)):
        return False, f"夜の回ではない（開始 {start:%H:%M}）"
    return True, "夜の回"

def read_log():
    try: return json.load(open(LOGF, encoding="utf-8"))
    except Exception: return dict(nights=[])

def write_log(L):
    os.makedirs(OPS, exist_ok=True)
    L["nights"] = L["nights"][-120:]
    json.dump(L, open(LOGF, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

def frame():
    df = pd.read_parquet(f"{W}/features.parquet")
    key = ["date", "jcd", "rno"]
    ok = (df.groupby(key)["lane"].transform("size") == 6) & (df.groupby(key)["ex_time"].transform("count") == 6)
    df = df[ok].copy(); df["win"] = (df["finish"] == 1).astype(int)
    return df.sort_values(key + ["lane"]).reset_index(drop=True)

def _s2cfg():
    try:
        cfg = json.load(open(f"{W}/engine_config.json"))
        old_s2 = cfg.get("engine") == "mix" and cfg.get("rollback", {}).get("select") == "select2"   # 本番が混ぜた形のときは、裏で動かす今のモデル（レース選びの二段目）として比べる
        return json.load(open(f"{W}/select2.json")) if cfg.get("select") == "select2" or old_s2 else None
    except Exception:
        return None

def evaluate(m, feats, ev, a, b, thr):
    from model import combo_probs, race_table
    raw = m.predict(ev[feats], num_iteration=m.best_iteration or None).reshape(-1, 6); P = raw / raw.sum(1, keepdims=True)
    C = combo_probs(P, a, b); r = race_table(ev, P, C)
    v = r.valid.values
    from model import actual_index
    ia = actual_index(r)
    ll = float(np.log(C[np.arange(len(ia))[ia >= 0], ia[ia >= 0]] + 1e-12).mean())
    conf = np.array([c[N - 1] for c in r.cum])
    sel = (conf >= thr) & v
    s2 = _s2cfg()
    if s2:   # 本番がレース選びの二段目のときは、同じ点数・同じ基準・風速4m以下で比べる（点数の係数と基準は固定）
        import select2 as S2
        sc = S2.score(P, C, s2)
        wind = r["wind"].fillna(0).values if "wind" in r else np.zeros(len(r))
        sel = (sc >= s2["thr"]) & (wind <= s2.get("max_wind", 4)) & v
    s = r[sel]
    hit = s.rank_actual <= N
    return dict(races=int(v.sum()), ll=ll, bets=len(s), hit=float(hit.mean()) if len(s) else None,
                roi_equal=float(s.loc[hit, "tri_pay"].sum() / (len(s) * N * 100)) if len(s) else None, thr=float(thr))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); ap.add_argument("--no-adopt", action="store_true")
    a = ap.parse_args()
    ok, why = when_ok(a.force)
    if not ok:
        print("nightly: skip", why); return
    L = read_log()
    target = (dt.datetime.now(JST).date() - dt.timedelta(days=1)).isoformat()   # 昨日（結果が確定した日）
    if not a.force and any(n.get("day") == target and n.get("status") != "error" for n in L["nights"]):
        print("nightly: already done for", target); return
    t0 = time.time()
    rec = dict(day=target, started=dt.datetime.now(JST).strftime("%Y-%m-%d %H:%M"))
    try:
        import lightgbm as lgb, features as F
        from retrain import train
        from model import choose_thr, race_table, combo_probs
        log("features"); subprocess.run([sys.executable, os.path.join(ROOT, "src/scripts/features.py")], check=True, stdout=subprocess.DEVNULL)
        cfg = json.load(open(f"{W}/engine_config.json"))
        mix = cfg.get("engine") == "mix"
        if mix:   # 本番は混ぜた形。ここで学習し直すのは裏で比べている今のモデルだけなので、基準の線もそちらのものを使い、入れ替えはしない（記録だけ）
            cfg = dict(cfg, thr=float(cfg["rollback"]["thr"]))
            rec["note_mix"] = "本番は混ぜた形のため、今のモデルの学習し直しは記録だけ（本番の設定は変えない）"
        feats = getattr(F, cfg.get("feats", "FEATS_V3"))
        df = frame()
        dmax = str(df.date.max())[:10]
        if dmax < target:
            rec.update(status="待ち", note=f"昨日（{target}）の結果がまだ取り込めていない（最新 {dmax}）"); raise StopIteration
        base = df[(df.date >= TRAIN_FROM) & (df.date < TRAIN_TO)]
        va = df[(df.date >= VALID_FROM) & (df.date < VALID_TO)]
        new = df[(df.date >= NEW_FROM) & (df.date <= target)]
        ev_from = (pd.Timestamp(target) - pd.Timedelta(days=EVAL_DAYS - 1))
        ev = df[(df.date >= ev_from) & (df.date <= target)]
        new_before = new[new.date < ev_from]
        rec.update(new_days=int(new.date.nunique()), new_races=len(new) // 6, eval_from=str(ev_from.date()), eval_to=target,
                   eval_races=len(ev) // 6, new_before_eval_races=len(new_before) // 6)
        champ = lgb.Booster(model_file=f"{W}/{cfg['model_file']}")
        def thr_of(m):
            raw = m.predict(va[feats], num_iteration=m.best_iteration or None).reshape(-1, 6); P = raw / raw.sum(1, keepdims=True)
            t = choose_thr(race_table(va, P, combo_probs(P, cfg["a"], cfg["b"])), N, cfg.get("target_hit", 0.8))
            return float(t) if t is not None else float(cfg["thr"])
        # 比べるときは、どちらも自信度の基準を同じ手順（検証期間で的中80%になる線）で引き直す
        th_c = thr_of(champ)
        rec["champion"] = dict(model=cfg["model_file"], version=cfg["version"], thr_live=float(cfg["thr"]),
                               **evaluate(champ, feats, ev, cfg["a"], cfg["b"], th_c))
        win = False
        if len(new_before) == 0:
            rec["challenger"] = None
            rec["verdict"] = f"比べる材料がまだない（評価期間 {rec['eval_from']}〜{target} より前の新しいレースが0R。新しいデータで判定できるのは {(pd.Timestamp(NEW_FROM) + pd.Timedelta(days=EVAL_DAYS)).date()} の夜から）"
        else:
            log(f"train challenger: base {len(base)//6}R + new {len(new_before)//6}R")
            mc = train(pd.concat([base, new_before]), va, feats)
            tc = thr_of(mc)
            rec["challenger"] = evaluate(mc, feats, ev, cfg["a"], cfg["b"], tc)
            c, h = rec["challenger"], rec["champion"]
            win = c["ll"] > h["ll"] and (c["hit"] or 0) >= (h["hit"] or 0) and (c["roi_equal"] or 0) >= (h["roi_equal"] or 0) and c["bets"] >= 10
            rec["verdict"] = ("勝ち（本番は混ぜた形なので記録だけ）" if mix else "勝ち（入れ替える）") if win else "負け・引き分け（今のモデルのまま）"
        # 今日までの全データで学習（入れ替える夜は本番に、そうでない夜は記録だけ）
        log(f"train full: base {len(base)//6}R + new {len(new)//6}R")
        mf = train(pd.concat([base, new]), va, feats)
        tf = thr_of(mf) + (float(cfg["thr"]) - th_c)   # 本番の線と手順の線の差（直前情報の見送り条件などの分）をそのまま引き継ぐ
        rec["full"] = dict(train_races=(len(base) + len(new)) // 6, trees=int(mf.best_iteration or mf.num_trees()), thr=float(tf))
        if win and not a.no_adopt and not mix:
            tag = target.replace("-", "")
            fn = f"win_model_n{tag}.txt"; mf.save_model(f"{W}/{fn}")
            old = cfg["model_file"]; major, minor = cfg["version"].split(".")[:2]
            cfg.update(version=f"{major}.{int(minor) + 1}", model_file=fn, thr=float(tf))
            cfg.setdefault("decisions", []).append(dict(date=dt.date.today().isoformat(), what="毎晩の学習し直しで入れ替え",
                verdict="採用", note=f"評価 {rec['eval_from']}〜{target}：対数尤度 {rec['challenger']['ll']:.4f}（今 {rec['champion']['ll']:.4f}）・的中 {rec['challenger']['hit']:.3f}（今 {rec['champion']['hit']:.3f}）"))
            json.dump(cfg, open(f"{W}/engine_config.json", "w"), ensure_ascii=False, indent=1)
            v = json.load(open(f"{W}/versions.json"))
            v.append(dict(version=cfg["version"], date=dt.date.today().isoformat(),
                          note=f"毎晩の学習し直しで入れ替え（{TRAIN_FROM}〜2025-06 と {NEW_FROM}〜{target} の結果で学習）。直近{EVAL_DAYS}日の比較で今のモデルより良かったため。過去の検証の表は前の版のまま。"))
            json.dump(v, open(f"{W}/versions.json", "w"), ensure_ascii=False, indent=1)
            files = [f"work/{fn}", "work/engine_config.json", "work/versions.json"]
            if old.startswith("win_model_n") and os.path.exists(f"{W}/{old}"):
                subprocess.run(["git", "-C", ROOT, "rm", "-q", "--cached", f"work/{old}"]); os.remove(f"{W}/{old}")
            subprocess.run(["git", "-C", ROOT, "add"] + files, check=True)
            rec["adopted"] = dict(model=fn, version=cfg["version"])
        else:
            rec["adopted"] = None
        rec["status"] = "done"
    except StopIteration:
        pass
    except Exception as e:
        rec.update(status="error", error=f"{type(e).__name__}: {str(e)[:200]}")
    rec["minutes"] = round((time.time() - t0) / 60, 1)
    L["nights"].append(rec); L["latest"] = rec
    L["note"] = "毎晩の学習し直しの記録。予想の記録は使わず、公式の競走成績だけで学習。入れ替えは直近28日の比較で勝った時だけ"
    write_log(L)
    log(json.dumps({k: rec.get(k) for k in ("day", "status", "verdict", "minutes", "adopted", "error")}, ensure_ascii=False))

if __name__ == "__main__":
    main()
