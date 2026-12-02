"""欠ける項目があっても予想するための調査（2026-12-02、ユーザーの依頼）。手動のワークフロー fallback_study.yml から動かす。

1) 過去の公式データ（番組表・競走成績）で、予想に使う項目が欠けるレースの割合を場ごとに数える
   - 展示タイム（6艇そろわない）／モーター2連率が0（新モーター等）／選手のそのコースの記録なし
2) 今の本番（v1.7：確率モデル＋レース選びの二段目）で、モーター0・コース記録なしのレースの的中率・回収率を数える
   → 目標（的中80%）を満たすなら、それらを見送りの理由から外してよい
3) 展示タイムと水面気象（風・波）を使わない「代わりのモデル」を、本番と同じ学習範囲・同じ作り方で作り、
   検証期間（2025-07〜12）で的中80%になる基準を決め、最終テスト（2026-01〜11）で確かめる
学習範囲・検証・最終テストの期間は本番と同じ（広げない）。予想の記録は使わない。
出力：work/fallback_study.json、work/win_model_noex.txt
"""
import datetime as dt, json, os, subprocess, sys, time
import numpy as np, pandas as pd
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
W = os.path.join(ROOT, "work")
TRAIN_FROM, TRAIN_TO = "2022-01-01", "2025-07-01"
VALID_FROM, VALID_TO = "2025-07-01", "2026-01-01"
TEST_FROM, TEST_TO = "2026-01-01", "2026-12-01"
N = 12
EX_FEATS = ["ex_time", "ex_rank", "ex_diff", "ex_dev"]
WX_FEATS = ["wind", "wave"]
VEN = {1:'桐生',2:'戸田',3:'江戸川',4:'平和島',5:'多摩川',6:'浜名湖',7:'蒲郡',8:'常滑',9:'津',10:'三国',11:'びわこ',12:'住之江',13:'尼崎',14:'鳴門',15:'丸亀',16:'児島',17:'宮島',18:'徳山',19:'下関',20:'若松',21:'芦屋',22:'福岡',23:'唐津',24:'大村'}

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def summ(sel, hit, pay, days):
    n = int(sel.sum())
    return dict(races=n, per_day=round(n / max(days, 1), 2), hit=round(float(hit[sel].mean()), 4) if n else None,
                roi_equal=round(float(pay[sel & hit].sum() / (n * N * 100)), 4) if n else None)

def thr_for(s, hit, target=0.80, min_n=60):
    o = np.argsort(-s); h = np.cumsum(hit[o]) / np.arange(1, len(o) + 1)
    ok = np.where((h >= target) & (np.arange(1, len(o) + 1) >= min_n))[0]
    return float(s[o][ok.max()]) if len(ok) else None

def main():
    import lightgbm as lgb, features as F, select2 as S2
    from model import combo_probs, race_table
    from retrain import train
    cfg = json.load(open(f"{W}/engine_config.json")); s2 = S2.load(ROOT)
    feats = getattr(F, cfg.get("feats", "FEATS_V3"))
    if not os.path.exists(f"{W}/features.parquet") or os.environ.get("REBUILD") == "1":
        log("features"); subprocess.run([sys.executable, f"{ROOT}/src/scripts/features.py"], check=True, stdout=subprocess.DEVNULL)
    df = pd.read_parquet(f"{W}/features.parquet")
    key = ["date", "jcd", "rno"]
    df = df[df.groupby(key)["lane"].transform("size") == 6].copy()
    df["win"] = (df["finish"] == 1).astype(int)
    df = df.sort_values(key + ["lane"]).reset_index(drop=True)
    g = df.groupby(key, sort=False)
    df["r_ex_ok"] = g["ex_time"].transform("count") == 6
    df["r_motor0"] = g["motor_2"].transform(lambda s: (s.fillna(0) <= 0).any())
    df["r_rc0"] = g["rc_n"].transform(lambda s: (s.fillna(0) < 1).any())
    out = dict(made=dt.datetime.now().isoformat(timespec="minutes"), periods=dict(train=[TRAIN_FROM, TRAIN_TO], valid=[VALID_FROM, VALID_TO], test=[TEST_FROM, TEST_TO]))

    # 1) 欠ける割合（場別）：最近1年（2025-12〜2026-11）と全期間
    def audit(d):
        r = d.groupby(key).first().reset_index()
        rows = []
        for j, x in r.groupby("jcd"):
            rows.append(dict(jcd=int(j), venue=VEN.get(int(j)), races=len(x), ex_missing=round(float((~x.r_ex_ok).mean()), 4),
                             motor0=round(float(x.r_motor0.mean()), 4), rc0=round(float(x.r_rc0.mean()), 4)))
        tot = dict(races=len(r), ex_missing=round(float((~r.r_ex_ok).mean()), 4), motor0=round(float(r.r_motor0.mean()), 4), rc0=round(float(r.r_rc0.mean()), 4))
        return dict(total=tot, by_venue=rows)
    out["audit_last12m"] = audit(df[(df.date >= "2025-12-01") & (df.date < TEST_TO)])
    out["audit_last30d"] = audit(df[df.date >= str((pd.Timestamp(df.date.max()) - pd.Timedelta(days=30)).date())])
    # 予想に使う各項目の「空・0」の割合（直近1年、艇単位）と、5%を超える場
    rec = df[(df.date >= "2025-12-01") & (df.date < TEST_TO)]
    feat_rows = []
    for f in feats:
        if f in ("lane", "jcd") or f not in rec: continue
        x = rec[f]; na = x.isna(); z = (x == 0) & ~na
        byv = rec.assign(_na=na, _z=z).groupby("jcd")[["_na", "_z"]].mean()
        feat_rows.append(dict(feat=f, missing=round(float(na.mean()), 4), zero=round(float(z.mean()), 4),
                              venues_missing_over5=[VEN.get(int(j)) for j, v in byv["_na"].items() if v > 0.05]))
    out["feature_missing_last12m"] = feat_rows
    log("featmiss", json.dumps([r for r in feat_rows if r["missing"] > 0.001 or r["zero"] > 0.01], ensure_ascii=False))
    out["audit_all"] = audit(df[df.date < TEST_TO])
    log("audit", json.dumps(out["audit_last12m"]["total"], ensure_ascii=False))

    def evalset(d, m, fs, thr, use_wind):
        raw = m.predict(d[fs], num_iteration=m.best_iteration or None).reshape(-1, 6); P = raw / raw.sum(1, keepdims=True)
        C = combo_probs(P, cfg["a"], cfg["b"]); r = race_table(d, P, C)
        sc = S2.score(P, C, s2)
        v = r.valid.values; hit = (r.rank_actual.values <= N) & v; pay = r.tri_pay.fillna(0).values
        wind_ok = (r["wind"].fillna(0).values <= s2.get("max_wind", 4)) if use_wind else np.ones(len(r), bool)
        days = r.date.nunique()
        return r, sc, v, hit, pay, wind_ok, days

    va_all = df[(df.date >= VALID_FROM) & (df.date < VALID_TO)]
    te_all = df[(df.date >= TEST_FROM) & (df.date < TEST_TO)]
    # 2) 本番モデル：展示がそろったレース（本番で判定できるレース）での、モーター0・コース記録なしの成績
    prod = lgb.Booster(model_file=f"{W}/{cfg['model_file']}")
    res2 = {}
    for nm, d in (("valid", va_all[va_all.r_ex_ok]), ("test", te_all[te_all.r_ex_ok])):
        r, sc, v, hit, pay, wok, days = evalset(d, prod, feats, None, True)
        base = (sc >= s2["thr"]) & wok & v
        m0 = r.r_motor0.values; r0 = r.r_rc0.values
        res2[nm] = dict(all=summ(base, hit, pay, days), motor0=summ(base & m0, hit, pay, days), rc0=summ(base & r0, hit, pay, days),
                        neither=summ(base & ~m0 & ~r0, hit, pay, days),
                        races_motor0=int((m0 & v).sum()), races_rc0=int((r0 & v).sum()), races=int(v.sum()))
    out["production_subsets"] = res2
    log("production", json.dumps(res2, ensure_ascii=False))

    # 3) 展示・水面気象なしの代わりのモデル
    fs = [f for f in feats if f not in EX_FEATS + WX_FEATS]
    tr = df[(df.date >= TRAIN_FROM) & (df.date < TRAIN_TO)]
    log(f"train noex: {len(tr)//6}R feats {len(fs)}")
    m = train(tr, va_all, fs)
    m.save_model(f"{W}/win_model_noex.txt")
    r, sc, v, hit, pay, wok, days = evalset(va_all, m, fs, None, False)
    thr = thr_for(np.where(v, sc, -99), hit)
    thr78 = thr_for(np.where(v, sc, -99), hit, 0.78)
    rt, st, vt, ht, pt, wt, dt_ = evalset(te_all, m, fs, None, False)
    noex = dict(model="win_model_noex.txt", feats_removed=EX_FEATS + WX_FEATS, trees=int(m.best_iteration or m.num_trees()), thr=thr,
                valid=summ((sc >= thr) & v, hit, pay, days) if thr is not None else None,
                test=summ((st >= thr) & vt, ht, pt, dt_) if thr is not None else None,
                thr_78=thr78, test_78=summ((st >= thr78) & vt, ht, pt, dt_) if thr78 is not None else None,
                test_noexrace=summ((st >= thr) & vt & ~rt.r_ex_ok.values, ht, pt, dt_) if thr is not None else None,
                all_races_test=summ(vt, ht, pt, dt_))
    # 参考：本番モデルの全レース（基準なし）
    out["noex"] = noex
    log("noex", json.dumps(noex, ensure_ascii=False))
    json.dump(out, open(f"{W}/fallback_study.json", "w"), ensure_ascii=False, indent=1, default=float)
    log("done")

if __name__ == "__main__":
    main()
