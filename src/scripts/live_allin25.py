"""今の本番（13点。2026-12-22〜は20R版）・20R版の記録（pool20）・全部入り13点の25R線（allin25）を、同じ期間で比べる並行記録
（2026-12-20〜。表示・購入には使わない。ユーザーの返事「25R線を記録して」）。
- 本番：state が bet・実際に出した金額（live_log の stakes。1レース3,600円）
- 20R版：item["pool20"]、全部入り25R線：item["allin25"]（go が真なら買う。combos と stake）。src/scripts/allin25.py
- 対象：allin25 が記録された日から。各レースの締切前の最後の記録（reconcile と同じ）。結果・払戻は公式の3連単
出力：work/live_record.json の "allin25"（reconcile の後に実行）"""
import datetime as dt, json, os
from live_rec_v3 import acc, add, fin
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")

def main():
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    A = dict(current13=acc(), pool20=acc(), allin25=acc())
    days, pending, recent, fb, wind_go = set(), 0, [], {}, 0
    for d in rec.get("races") or []:
        al = d.get("allin25")
        if not isinstance(al, dict) or "go" not in al: continue
        if d.get("model") == "noex": continue
        pl = d.get("pool20") if isinstance(d.get("pool20"), dict) else {}
        go = dict(current13=d.get("state") == "bet", pool20=bool(pl.get("go")), allin25=bool(al.get("go")))
        if not any(go.values()): continue
        if not d.get("result") or d.get("tri_pay") is None: pending += 1; continue
        days.add(d["day"]); pay = float(d["tri_pay"]); h = {}
        if go["current13"]: h["current13"] = add(A["current13"], d["day"], d.get("combos") or [], d.get("stakes"), d["result"], pay)
        if go["pool20"]: h["pool20"] = add(A["pool20"], d["day"], pl["combos"], pl.get("stake"), d["result"], pay)
        if go["allin25"]:
            h["allin25"] = add(A["allin25"], d["day"], al["combos"], al.get("stake"), d["result"], pay)
            k_ = al.get("fb") or "full"; fb[k_] = fb.get(k_, 0) + 1
            wind_go += int(any(str(f).startswith("風速") for f in (d.get("flags") or [])))
        recent.append(dict(day=d["day"], venue=d.get("venue"), rno=d.get("rno"), result=d["result"], pay=pay, **h))
    nd = len(days)
    out = dict(updated=dt.date.today().isoformat(), days=nd, races_pending=pending, **{k: fin(v, nd) for k, v in A.items()},
               allin25_kinds=fb, allin25_wind_races=wind_go, recent=recent[-60:],
               note="今の本番（13点）・20R版・全部入り13点の25R線（5つの予想を重み付きで合わせた確率・線0.73709・確率の6乗・風の見送りなし）の同じ期間での比較。"
                    "全部入りは Trio20 が無いと本番の確率で線0.75268（no_t20）、本番が混ぜた形でないと本番と同じ判定（prod）。締切前の最後の記録で数える。お金は使わない記録")
    rec["allin25"] = out
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "recent"}, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
