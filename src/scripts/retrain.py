"""再学習（重みの更新）を1コマンドで行う。

  python src/scripts/retrain.py --valid-from 2025-07-01 --test-from 2026-01-01 --test-to 2026-11-30          # 比較レポートだけ作る
  python src/scripts/retrain.py --valid-from 2025-07-01 --test-from 2026-01-01 --test-to 2026-11-30 --apply  # 良くなっていれば切り替える

やること（順番）:
  1. raw/ の番組表・競走成績を解析して work/*.parquet を作り直す（parse.py）
  2. 特徴量を作り直す（features.py → work/features.parquet）
  3. 新しいモデルを学習（学習開始日は TRAIN_FROM で固定。前に広げない）
  4. 新旧モデルを同じ検証期間・最終テスト期間で比べる（自信度の線は検証期間で決める）
     直前情報の見送り条件・データ不足ルール・金額配分（払戻をそろえる）まで本番と同じ手順で計算
  5. レポートを work/retrain_report_<tag>.json に保存
  6. --apply のときだけ、最終テストで「的中率が下がらず、回収率が上がった」場合に本番設定を切り替え、version を上げる
"""
import argparse, datetime as dt, json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, lightgbm as lgb

ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import features as F
from model import combo_probs, actual_index, fit_ab, race_table, choose_thr, wilson, PERMS
from scrape_official import fetch, parse_beforeinfo, parse_odds3t

W = os.path.join(ROOT, "work")
TRAIN_FROM = "2022-01-01"   # 確定：学習データの開始日。勝手に前へ広げない（docs/DATA_SPEC.md 11章）
N, BUDGET = 12, 2400

def log(*a): print(dt.datetime.now().strftime("%H:%M:%S"), *a, flush=True)

def load_split(valid_from, test_from, test_to):
    df = pd.read_parquet(f"{W}/features.parquet")
    key = ["date", "jcd", "rno"]
    df = df[(df.date >= TRAIN_FROM) & (df.date <= test_to)]
    ok = (df.groupby(key)["lane"].transform("size") == 6) & (df.groupby(key)["ex_time"].transform("count") == 6)
    df = df[ok].copy(); df["win"] = (df["finish"] == 1).astype(int)
    df = df.sort_values(key + ["lane"]).reset_index(drop=True)
    return (df[df.date < valid_from], df[(df.date >= valid_from) & (df.date < test_from)], df[df.date >= test_from])

def train(tr, va, feats):
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=1)
    dtr = lgb.Dataset(tr[feats], tr["win"], categorical_feature=["jcd"])
    dva = lgb.Dataset(va[feats], va["win"], categorical_feature=["jcd"], reference=dtr)
    return lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])

def score(m, feats, va, te, ab=None, thr=None):
    def probs(d):
        raw = m.predict(d[feats], num_iteration=m.best_iteration or None).reshape(-1, 6); return raw / raw.sum(1, keepdims=True)
    Pva, Pte = probs(va), probs(te)
    key = ["date", "jcd", "rno"]
    rv = va.groupby(key, sort=False).first().reset_index(); iv = actual_index(rv)
    if ab is None:
        ll, a, b = fit_ab(Pva[iv >= 0], iv[iv >= 0])
    else:
        a, b = ab; C = combo_probs(Pva, a, b); ll = float(np.log(C[np.arange(len(iv))[iv >= 0], iv[iv >= 0]] + 1e-12).mean())
    rva = race_table(va, Pva, combo_probs(Pva, a, b)); rte = race_table(te, Pte, combo_probs(Pte, a, b))
    if thr is None: thr = choose_thr(rva, N, 0.8)
    return dict(ll=ll, a=a, b=b, thr=thr, rva=rva, rte=rte)

def candidates(r, thr):
    c = np.array([x[N - 1] for x in r.cum]); return r[(c >= thr) & r.valid.values].assign(conf=c[(c >= thr) & r.valid.values])

def ensure_pages(rows):
    jobs = [(k, x.date.strftime("%Y%m%d"), int(x.jcd), int(x.rno)) for _, x in rows.iterrows() for k in ("beforeinfo", "odds3t")]
    # fetch() はキャッシュ（cache/）があれば取りに行かない。公式サイトへの負担を抑えるため同時3本まで、
    # アクセスの開始は FETCH_GAP 秒以上あける（scrape_official。2026-12-03、以前は同時16本）
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda j: fetch(*j), jobs))

def backtest(rows, feats_df):
    """本番と同じ見送り条件 + 払戻をそろえる配分で、レースごとの投資・払戻を出す。"""
    g = feats_df.groupby(["date", "jcd", "rno"]).agg(rc_min=("rc_n", "min"), motor_min=("motor_2", "min"))
    out = []
    for _, x in rows.iterrows():
        hd = x.date.strftime("%Y%m%d")
        bi, oh = fetch("beforeinfo", hd, int(x.jcd), int(x.rno)), fetch("odds3t", hd, int(x.jcd), int(x.rno))
        if not bi or not oh: continue
        b = parse_beforeinfo(bi); o, _ = parse_odds3t(oh)
        axis = int(np.argmax(x.p1)) + 1
        k = (x.date, x.jcd, x.rno)
        if k not in g.index or g.loc[k].rc_min < 1 or not (g.loc[k].motor_min > 0): continue          # データ不足
        if b["st"].get(axis, {}).get("course") not in (None, axis): continue                         # 軸艇が枠なりでない
        if b["boats"].get(axis, {}).get("parts"): continue                                            # 軸艇に部品交換
        if (b["weather"].get("wind") or 0) > 4: continue                                              # 風速5m以上
        cum = np.array(x.cum); p = np.diff(np.concatenate([[0], cum]))[:N]
        combos = ["%d-%d-%d" % tuple(PERMS[i] + 1) for i in x.order[:N]]
        od = [o.get(c) for c in combos]
        w = np.array([1 / v for v in od]) if all(od) else p
        amt = np.maximum(100, np.round(BUDGET * w / w.sum() / 100) * 100)
        ret = sum(a / 100 * x.tri_pay for c, a in zip(combos, amt) if c == x.tri)
        out.append(dict(date=x.date, jcd=int(x.jcd), rno=int(x.rno), conf=float(x.conf), tri=x.tri, tri_pay=x.tri_pay,
                        rank_actual=int(x.rank_actual), a_n=N, a_inv=float(amt.sum()), a_ret=float(ret), a_hit=x.tri in combos))
    return pd.DataFrame(out)

def summary(bt, total):
    n = len(bt); k = int(bt.a_hit.sum()) if n else 0; lo, hi = wilson(k, n) if n else (None, None)
    bins = {}
    for lo_, hi_, lab in [(0, .70, "70%未満"), (.70, .72, "70〜72%"), (.72, .75, "72〜75%"), (.75, 2, "75%以上")]:
        s = bt[(bt.conf >= lo_) & (bt.conf < hi_)] if n else bt
        if len(s): bins[lab] = dict(n=len(s), hit=float(s.a_hit.mean()), roi=float(s.a_ret.sum() / s.a_inv.sum()))
    return dict(n=n, hit=k / n if n else None, lo=lo, hi=hi, roi=float(bt.a_ret.sum() / bt.a_inv.sum()) if n else None,
                skip=1 - n / total if total else None, by_conf=bins)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valid-from", required=True); ap.add_argument("--test-from", required=True); ap.add_argument("--test-to", required=True)
    ap.add_argument("--tag", default=dt.date.today().strftime("%Y%m%d")); ap.add_argument("--apply", action="store_true")
    ap.add_argument("--skip-parse", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(f"{W}/engine_config.json"))
    if not a.skip_parse:
        log("1/6 parse"); subprocess.run([sys.executable, os.path.join(ROOT, "src/scripts/parse.py")], check=True)
        log("2/6 features"); subprocess.run([sys.executable, os.path.join(ROOT, "src/scripts/features.py")], check=True)
    feats = getattr(F, cfg.get("feats", "FEATS_V3"))
    tr, va, te = load_split(a.valid_from, a.test_from, a.test_to)
    log(f"3/6 train new model: train {len(tr)//6}R valid {len(va)//6}R test {len(te)//6}R")
    m_new = train(tr, va, feats)
    s_new = score(m_new, feats, va, te)
    m_cur = lgb.Booster(model_file=f"{W}/{cfg['model_file']}")
    s_cur = score(m_cur, feats, va, te, ab=(cfg["a"], cfg["b"]))   # 現行モデルも同じ期間で、自信度の線は検証期間で引き直す
    res = {}
    fd = pd.read_parquet(f"{W}/features.parquet", columns=["date", "jcd", "rno", "rc_n", "motor_2"])
    for name, s in (("current", s_cur), ("new", s_new)):
        res[name] = dict(valid_ll=s["ll"], thr=s["thr"])
        for part, r in (("valid", s["rva"]), ("test", s["rte"])):
            cand = candidates(r, s["thr"])
            log(f"4/6 {name} {part}: candidates {len(cand)} → fetching pre-race pages if missing")
            ensure_pages(cand)
            bt = backtest(cand, fd)
            bt.to_parquet(f"{W}/bt_{part}_{name}_{a.tag}.parquet")
            res[name][part] = summary(bt, int(r.valid.sum()))
    better = (res["new"]["test"]["roi"] or 0) > (res["current"]["test"]["roi"] or 0) and \
             (res["new"]["test"]["hit"] or 0) >= (res["current"]["test"]["hit"] or 0) and res["new"]["valid_ll"] >= res["current"]["valid_ll"]
    rep = dict(tag=a.tag, train_from=TRAIN_FROM, valid_from=a.valid_from, test_from=a.test_from, test_to=a.test_to,
               result=res, adopt=better)
    json.dump(rep, open(f"{W}/retrain_report_{a.tag}.json", "w"), ensure_ascii=False, indent=1, default=float)
    log("5/6 report", f"{W}/retrain_report_{a.tag}.json", "adopt=", better)
    for nm in ("current", "new"):
        t = res[nm]["test"]; print(f"  {nm}: 最終テスト {t['n']}R 的中率 {t['hit']*100:.1f}%／目標80%  回収率 {t['roi']*100:.1f}%／目標90%")
    if a.apply and better:
        log("6/6 apply")
        m_new.save_model(f"{W}/win_model_{a.tag}.txt")
        old = cfg["version"]; major, minor = old.split(".")
        cfg.update(version=f"{major}.{int(minor) + 1}", model_file=f"win_model_{a.tag}.txt", thr=s_new["thr"], a=s_new["a"], b=s_new["b"])
        json.dump(cfg, open(f"{W}/engine_config.json", "w"), ensure_ascii=False, indent=1)
        for part in ("valid", "test"):
            shutil.copy(f"{W}/bt_{part}_new_{a.tag}.parquet", f"{W}/bt_{part}_current.parquet")
        json.dump(dict(valid=int(s_new["rva"].valid.sum()), test=int(s_new["rte"].valid.sum()), test_from=a.test_from, test_to=a.test_to,
                       valid_from=a.valid_from), open(f"{W}/bt_totals.json", "w"))
        v = json.load(open(f"{W}/versions.json"))
        t = res["new"]["test"]
        v.append(dict(version=cfg["version"], date=dt.date.today().isoformat(),
                      note=f"再学習（{TRAIN_FROM}〜{a.valid_from}で学習）。最終テスト {a.test_from}〜{a.test_to}：{t['n']}R・的中率{t['hit']*100:.1f}%・回収率{t['roi']*100:.1f}%。"))
        json.dump(v, open(f"{W}/versions.json", "w"), ensure_ascii=False, indent=1)
    elif a.apply:
        log("6/6 not applied: 新モデルが現行より良くなっていないため切り替えません")

if __name__ == "__main__":
    main()
