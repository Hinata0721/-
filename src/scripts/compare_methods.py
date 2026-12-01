"""モデルの計算方法の比較（v1.6 と同じ学習・検証・最終テスト期間、同じ見送り条件、同じ金額配分）。

比べる方法:
  current   : LightGBM 二値分類（今の方式。各艇が1着になるかを学習し、レース内で正規化）
  lambdarank: LightGBM ランキング学習（レース内の着順を直接学習）
  hgb       : scikit-learn の HistGradientBoosting（別実装の勾配ブースティング）
  logistic  : ロジスティック回帰（線形モデル。基準として）
  ensemble  : current と lambdarank の確率の平均
採用ルール: 最終テストで「的中率か回収率が1.0ポイント以上良くなり、もう片方が0.5ポイント以上悪くならず、
            検証期間でも的中率・回収率がどちらも悪化しない」場合だけ採用。
"""
import json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import features as F
import retrain as R
from model import combo_probs, actual_index, fit_ab, race_table, choose_thr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

W = os.path.join(ROOT, "work")
VALID_FROM, TEST_FROM, TEST_TO = "2025-07-01", "2026-01-01", "2026-11-30"

def probs_from(raw):
    P = np.asarray(raw).reshape(-1, 6); P = np.clip(P, 1e-9, None); return P / P.sum(1, keepdims=True)

def main():
    feats = F.FEATS_V3
    tr, va, te = R.load_split(VALID_FROM, TEST_FROM, TEST_TO)
    key = ["date", "jcd", "rno"]
    out = {}
    preds = {}
    # current
    m = R.train(tr, va, feats)
    preds["current"] = (probs_from(m.predict(va[feats], num_iteration=m.best_iteration)), probs_from(m.predict(te[feats], num_iteration=m.best_iteration)))
    # lambdarank (relevance: 1着=3, 2着=2, 3着=1, 他0)
    def rel(d): return d["finish"].map({1: 3, 2: 2, 3: 1}).fillna(0).astype(int)
    gtr = tr.groupby(key, sort=False).size().values; gva = va.groupby(key, sort=False).size().values
    dtr = lgb.Dataset(tr[feats], rel(tr), group=gtr, categorical_feature=["jcd"])
    dva = lgb.Dataset(va[feats], rel(va), group=gva, categorical_feature=["jcd"], reference=dtr)
    mr = lgb.train(dict(objective="lambdarank", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                        bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=1, lambdarank_truncation_level=3, eval_at=[1, 3]),
                   dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    def softmax_score(s):
        s = np.asarray(s).reshape(-1, 6); e = np.exp(s - s.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
    # ランキングの得点を確率に変換する温度は検証期間の1着の対数尤度で決める
    sva, ste = mr.predict(va[feats], num_iteration=mr.best_iteration), mr.predict(te[feats], num_iteration=mr.best_iteration)
    win_va = va["win"].values.reshape(-1, 6)
    best = max((float(np.log((softmax_score(sva * t) * win_va).sum(1) + 1e-12).mean()), t) for t in np.arange(0.2, 3.01, 0.1))
    preds["lambdarank"] = (softmax_score(sva * best[1]), softmax_score(ste * best[1]))
    # HistGradientBoosting
    Xtr = tr[feats].astype(float); hg = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=63,
                                                                     min_samples_leaf=200, early_stopping=True, validation_fraction=0.1,
                                                                     random_state=1, categorical_features=[feats.index("jcd")])
    hg.fit(Xtr, tr["win"])
    preds["hgb"] = (probs_from(hg.predict_proba(va[feats].astype(float))[:, 1]), probs_from(hg.predict_proba(te[feats].astype(float))[:, 1]))
    # logistic
    lf = [f for f in feats if f != "jcd"]
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
    samp = tr.sample(min(len(tr), 400000), random_state=1)
    lr.fit(samp[lf], samp["win"])
    preds["logistic"] = (probs_from(lr.predict_proba(va[lf])[:, 1]), probs_from(lr.predict_proba(te[lf])[:, 1]))
    preds["ensemble"] = tuple((a + b) / 2 for a, b in zip(preds["current"], preds["lambdarank"]))

    fd = pd.read_parquet(f"{W}/features.parquet", columns=["date", "jcd", "rno", "rc_n", "motor_2"])
    rv = va.groupby(key, sort=False).first().reset_index(); iv = actual_index(rv)
    for name, (Pva, Pte) in preds.items():
        ll, a, b = fit_ab(Pva[iv >= 0], iv[iv >= 0])
        rva = race_table(va, Pva, combo_probs(Pva, a, b)); rte = race_table(te, Pte, combo_probs(Pte, a, b))
        thr = choose_thr(rva, 12, 0.8)
        res = dict(valid_ll=ll, thr=thr)
        for part, r in (("valid", rva), ("test", rte)):
            cand = R.candidates(r, thr); R.ensure_pages(cand)
            bt = R.backtest(cand, fd); bt.to_parquet(f"{W}/bt_method_{name}_{part}.parquet")
            res[part] = R.summary(bt, int(r.valid.sum()))
        out[name] = res
        t, v = res["test"], res["valid"]
        print(f"{name:10s} ll={ll:.5f} 検証 {v['n']}R 的中{v['hit']*100:.1f}% 回収{v['roi']*100:.1f}% | 最終テスト {t['n']}R 的中{t['hit']*100:.1f}%"
              f"({t['lo']*100:.1f}-{t['hi']*100:.1f}) 回収{t['roi']*100:.1f}%", flush=True)
    c = out["current"]
    for name, r in out.items():
        if name == "current": continue
        dh, dr = (r["test"]["hit"] - c["test"]["hit"]) * 100, (r["test"]["roi"] - c["test"]["roi"]) * 100
        vh, vr = (r["valid"]["hit"] - c["valid"]["hit"]) * 100, (r["valid"]["roi"] - c["valid"]["roi"]) * 100
        r["adopt"] = bool(((dh >= 1.0 and dr >= -0.5) or (dr >= 1.0 and dh >= -0.5)) and vh >= 0 and vr >= 0)
        r["diff"] = dict(test_hit=dh, test_roi=dr, valid_hit=vh, valid_roi=vr)
    json.dump(out, open(f"{W}/method_compare.json", "w"), ensure_ascii=False, indent=1, default=float)
    print({k: v.get("adopt") for k, v in out.items()})

if __name__ == "__main__":
    main()
