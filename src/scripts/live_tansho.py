"""⑦ 単勝の並行記録の集計（表示・購入には使わない。2026-12-03 検証で見つけた形を本番の予想で確かめるため）
- 形：モデルの1着確率がいちばん高い艇の確率が 0.75 以上のレースで、その艇の単勝を1点買う（選ぶのにオッズは使わない）
- 対象：live_log の各レースで締切前の最後の記録。展示ありのモデル（model が main）だけ。結果・払戻は公式の競走成績（K）の単勝
- 過去データ（公式の単勝払戻）での見込み：検証期間 1日19.7R・的中81.0%・回収94.0%、テスト期間 1日20.6R・的中81.8%・回収95.0%
出力：work/live_record.json の "tansho75"（reconcile の後に実行）"""
import datetime as dt, json, os, sys
import pandas as pd
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")
import livelog  # 記録は日ごとのファイルに分けてある（2026-12-06）。古い日→今日の順に読む
THR = 0.75

def k_tan():
    p = f"{W}/k_races.parquet"
    if not os.path.exists(p): return {}
    k = pd.read_parquet(p, columns=["date", "jcd", "rno", "tan", "tan_pay"]); k["date"] = pd.to_datetime(k["date"]).dt.strftime("%Y-%m-%d")
    return {(d, int(j), int(r)): (t, p_) for d, j, r, t, p_ in k.itertuples(index=False)}

def main():
    res = k_tan(); last = {}
    for line in livelog.lines("live_log"):
        d = json.loads(line)
        wp = d.get("win_probs")
        if not wp or len(wp) != 6 or d.get("model") == "noex": continue
        at = (d.get("at") or "")[11:16]; dl = d.get("deadline") or ""
        if not (at and dl and at < dl): continue
        last[(d["day"], int(d["jcd"]), int(d["rno"]))] = d
    t = dict(races=0, hits=0, inv=0.0, ret=0.0); days = set(); pending = 0; recent = []
    for k, d in sorted(last.items()):
        wp = [float(x) for x in d["win_probs"]]; p = max(wp); b = wp.index(p) + 1
        if p < THR: continue
        if k not in res or res[k][1] is None or res[k][1] != res[k][1]: pending += 1; continue
        tan, pay = res[k]; days.add(k[0])
        hit = str(tan).strip() == str(b); r = float(pay) if hit else 0.0
        t["races"] += 1; t["hits"] += int(hit); t["inv"] += 100.0; t["ret"] += r
        recent.append(dict(day=k[0], jcd=k[1], rno=k[2], boat=b, prob=round(p, 3), hit=hit, ret=r))
    t["hit"] = t["hits"] / t["races"] if t["races"] else None; t["roi"] = t["ret"] / t["inv"] if t["inv"] else None
    t["per_day"] = t["races"] / len(days) if days else None
    out = dict(updated=dt.date.today().isoformat(), threshold=THR, races_pending=pending, days=len(days), tansho75=t, recent=recent[-60:],
               note="単勝1点（モデルの1着確率0.75以上の艇）の並行記録。表示・購入には使わない。各レースの締切前の最後の記録で数える")
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    rec["tansho75"] = out
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "recent"}, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
