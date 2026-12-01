"""展示データ（展示ST・展示進入・チルト・部品交換）をモデルに入れる検証（スナップショットが1シーズン分たまってから）。

  python src/scripts/exhibit_check.py

- スナップショットのある日が90日未満なら「データ不足」と報告して終わる。
- 90日以上あれば、スナップショット期間のレースだけで「今の特徴量」と「＋展示データ」の2つのモデルを学習し、
  期間を前60%＝学習／次20%＝検証／最後20%＝テストに分けて、12点・自信度の線（検証で80%）で的中率・回収率（均等）を比べる。
- 結果は reports/exhibit_check_latest.json。両方の期間で的中率・回収率が下がらず、どちらかが1ポイント以上上がった場合だけ
  「採用候補」とする。本番の予想に組み込む作業は、レポートを見たうえで行う（自動では切り替えない）。
"""
import datetime as dt, glob, gzip, json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import features as F
from model import combo_probs, actual_index, fit_ab, race_table, choose_thr, evaluate
MIN_DAYS = 90

def mins(hhmm): h, m = map(int, hhmm.split(":")); return h * 60 + m

def load_snap():
    rows = []
    for f in sorted(glob.glob(f"{ROOT}/snapshots/*/*/*.jsonl.gz")):
        last = {}
        for line in gzip.open(f, "rt", encoding="utf-8"):
            r = json.loads(line)
            if mins(r["deadline"]) - mins(r["at"]) < 0: continue
            last[(r["jcd"], r["rno"])] = r  # 締切前で最後の取得
        for (jcd, rno), r in last.items():
            b = r.get("beforeinfo") or {}
            st = {int(k): v for k, v in (b.get("st") or {}).items()}
            boats = {int(k): v for k, v in (b.get("boats") or {}).items()}
            sts = {l: v.get("st") for l, v in st.items() if v.get("st") is not None}
            for lane in range(1, 7):
                s = sts.get(lane)
                rank = 1 + sum(1 for l, v in sts.items() if l != lane and s is not None and abs(v) < abs(s)) if s is not None else np.nan
                rows.append(dict(date=pd.Timestamp(r["day"]), jcd=jcd, rno=rno, lane=lane, ex_st=s if s is not None else np.nan,
                                 ex_st_rank=rank, ex_course=(st.get(lane) or {}).get("course", np.nan),
                                 ex_waku=float((st.get(lane) or {}).get("course") == lane) if st else np.nan,
                                 tilt=(boats.get(lane) or {}).get("tilt", np.nan), parts=float(bool((boats.get(lane) or {}).get("parts")))))
    return pd.DataFrame(rows)

def main():
    snap = load_snap()
    days = snap["date"].nunique() if len(snap) else 0
    rep = dict(checked_at=dt.datetime.now().isoformat(timespec="minutes"), snapshot_days=int(days), required_days=MIN_DAYS)
    os.makedirs(f"{ROOT}/reports", exist_ok=True)
    if days < MIN_DAYS:
        rep["status"] = f"データ不足（{days}日／{MIN_DAYS}日）。検証していません"
    else:
        df = pd.read_parquet(f"{ROOT}/work/features.parquet")
        df = df.merge(snap, on=["date", "jcd", "rno", "lane"], how="inner")
        key = ["date", "jcd", "rno"]
        ok = (df.groupby(key)["lane"].transform("size") == 6) & (df.groupby(key)["ex_time"].transform("count") == 6) & df["finish"].notna()
        df = df[ok].copy(); df["win"] = (df["finish"] == 1).astype(int); df = df.sort_values(key + ["lane"]).reset_index(drop=True)
        dates = sorted(df.date.unique()); d1, d2 = dates[int(len(dates) * .6)], dates[int(len(dates) * .8)]
        tr, va, te = df[df.date < d1], df[(df.date >= d1) & (df.date < d2)], df[df.date >= d2]
        out = {}
        for name, feats in (("今の特徴量", F.FEATS_V3), ("＋展示データ", F.FEATS_V3 + ["ex_st", "ex_st_rank", "ex_course", "ex_waku", "tilt", "parts"])):
            m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, verbose=-1, seed=1),
                          lgb.Dataset(tr[feats], tr["win"]), 2000, valid_sets=[lgb.Dataset(va[feats], va["win"])],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            P = lambda d: (lambda r: r / r.sum(1, keepdims=True))(m.predict(d[feats], num_iteration=m.best_iteration).reshape(-1, 6))
            Pva, Pte = P(va), P(te)
            rv = va.groupby(key, sort=False).first().reset_index(); iv = actual_index(rv)
            ll, a, b = fit_ab(Pva[iv >= 0], iv[iv >= 0])
            rva, rte = race_table(va, Pva, combo_probs(Pva, a, b)), race_table(te, Pte, combo_probs(Pte, a, b))
            thr = choose_thr(rva, 12, 0.8, min_n=20)
            out[name] = dict(valid=evaluate(rva, 12, thr) if thr else None, test=evaluate(rte, 12, thr) if thr else None, valid_ll=ll)
        rep["results"] = out
        base, new = out["今の特徴量"], out["＋展示データ"]
        good = all(x and x.get("test") for x in (base, new))
        if good:
            dh = (new["test"]["hit"] - base["test"]["hit"]) * 100; dr = (new["test"]["roi"] - base["test"]["roi"]) * 100
            vh = (new["valid"]["hit"] - base["valid"]["hit"]) * 100; vr = (new["valid"]["roi"] - base["valid"]["roi"]) * 100
            rep["adopt_candidate"] = bool(min(dh, dr, vh, vr) >= 0 and max(dh, dr) >= 1.0)
            rep["status"] = f"テスト：的中率 {dh:+.1f}pt・回収率 {dr:+.1f}pt。{'採用候補' if rep['adopt_candidate'] else '採用しない'}"
        else:
            rep["status"] = "比較できませんでした（予想を出せるレースが少なすぎる）"
    json.dump(rep, open(f"{ROOT}/reports/exhibit_check_latest.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(rep["status"])

if __name__ == "__main__":
    main()
