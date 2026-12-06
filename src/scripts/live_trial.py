"""回収重視の試し記録（別枠。おすすめではない・お金はかけない。13点の記録・判定には触らない）
ユーザーの選択：2026-12-06「別枠で出す」「進めて」（大きいレースの1点）、「一緒に出す」（毎日の2点）。選ぶのにオッズは使わない。
- big：公式の格が SG か G1（PG1 は公式では G1 の扱い）のレースで、本番の予想（混ぜた形・展示あり）の3連単1番目の確率が 0.115 以上なら、
  その1点を100円で買ったことにする。0.115 は2025年の大きいレースで確率の上位10%に入る線。12/15（大村グランプリ初日）から。
  過去の検証（公式の払戻）：2025年1〜6月 149R・的中20.8%・回収142.6%／7〜12月 161R・16.1%・109.2%／2026年1〜11月 281R・20.3%・125.2%。
  約150通り試した中でいちばんよかった形なので、実際の回収はこれより低い見込み。一般戦で同じ形は約90%
- daily2：すべてのレースで、3連単の1番目と2番目の確率の合計が 0.3833 以上なら、その2点を100円ずつ。0.3833 は2025年に1日約1Rになる線。12/7から。
  過去の検証：2025年1〜6月 1日0.8R・的中52.7%・回収102.6%／7〜12月 1.2R・48.4%・100.8%／2026年1〜11月 1.0R・51.1%・100.6%
- 対象：live_record の races（reconcile が各レースの締切前の最後の記録に結果を付けたもの）。展示ありの混ぜた形（model main・engine mix）だけ
出力：work/live_record.json の "trial"（reconcile の後に実行）"""
import datetime as dt, json, os
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")
TRACKS = [
    dict(id="big", name="大きいレースの3連単1点", start="2026-12-15", K=1, thr=0.115, grades=["SG", "G1"],
         rule="SG・PG1・G1のレースで、1番目の買い目の確率が11.5%以上のときだけ、3連単を1点100円",
         backtest=[dict(span="2025年1〜6月", races=149, hit=0.208, roi=1.426), dict(span="2025年7〜12月", races=161, hit=0.161, roi=1.092),
                   dict(span="2026年1〜11月", races=281, hit=0.203, roi=1.252)],
         caution="約150通り試した中でいちばんよかった形なので、実際の回収率はこれより低い見込みです。的中は5回に1回ほどで、外れが続くこともあります。"),
    dict(id="daily2", name="毎日の3連単2点（1日1Rほど）", start="2026-12-07", K=2, thr=0.3833, grades=None,
         rule="すべてのレースで、1番目と2番目の買い目の確率の合計が38.3%以上のときだけ、3連単を2点100円ずつ",
         backtest=[dict(span="2025年1〜6月", per_day=0.8, hit=0.527, roi=1.026), dict(span="2025年7〜12月", per_day=1.2, hit=0.484, roi=1.008),
                   dict(span="2026年1〜11月", per_day=1.0, hit=0.511, roi=1.006)],
         caution="過去の回収率は100%を少し超える程度で、大きく勝つ形ではありません。1レースも選ばれない日もあります。"),
]


def track(tr, races):
    rows, t, days = [], dict(races=0, hits=0, inv=0.0, ret=0.0), set()
    for d in races:
        if (d.get("day") or "") < tr["start"]: continue
        if tr["grades"] and d.get("grade") not in tr["grades"]: continue
        if d.get("model") != "main" or d.get("engine") != "mix": continue
        cs, ps = d.get("combos") or [], d.get("probs") or []
        K = tr["K"]
        if len(cs) < K or len(ps) < K: continue
        p = sum(float(x) for x in ps[:K])
        if p < tr["thr"]: continue
        r = dict(day=d["day"], jcd=int(d["jcd"]), rno=int(d["rno"]), venue=d.get("venue"), grade=d.get("grade"),
                 deadline=d.get("deadline"), combos=cs[:K], prob=round(p, 3), result=d.get("result") or None)
        pay = d.get("tri_pay")
        if r["result"] and pay is not None and pay == pay:
            r["hit"] = r["result"] in r["combos"]; r["ret"] = float(pay) if r["hit"] else 0.0
            t["races"] += 1; t["hits"] += int(r["hit"]); t["inv"] += 100.0 * K; t["ret"] += r["ret"]; days.add(r["day"])
        rows.append(r)
    t["hit"] = t["hits"] / t["races"] if t["races"] else None
    t["roi"] = t["ret"] / t["inv"] if t["inv"] else None
    rows.sort(key=lambda r: (r["day"], r.get("deadline") or "", r["jcd"], r["rno"]), reverse=True)
    out = {k: v for k, v in tr.items()}
    out.update(total=t, days=len(days), pending=sum(1 for r in rows if "hit" not in r), rows=rows[:120])
    return out


def main():
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    races = rec.get("races") or []
    rec["trial"] = dict(updated=dt.date.today().isoformat(), tracks=[track(tr, races) for tr in TRACKS],
                        note="回収重視の試し記録。おすすめではなく、お金はかけない。各レースの締切前の最後の予想で数える")
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    for x in rec["trial"]["tracks"]:
        print(x["id"], json.dumps(x["total"], ensure_ascii=False, default=float), "pending", x["pending"])


if __name__ == "__main__":
    main()
