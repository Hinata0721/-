"""今の本番（13点）と、着差補正つき13点（margin13）を、同じ期間・同じ見送り条件で比べる並行記録
（2026-12-12〜。表示・購入には使わない。ユーザーの依頼「記録して」）。
- 本番：state が bet・実際に出した金額（live_log の stakes。1レース3,600円）
- 着差補正つき：predict.py が item["margin13"] に残したもの（go が真なら買う。combos と stake）。src/scripts/margin13.py
- 対象：margin13 が記録された日から。各レースの締切前の最後の記録（reconcile と同じ）。結果・払戻は公式の3連単
出力：work/live_record.json の "margin13"（reconcile の後に実行）"""
import datetime as dt, json, os
from live_rec_v3 import acc, add, fin
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")

def main():
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    A = dict(current13=acc(), margin13=acc())
    days, pending, recent, same, gained, lost = set(), 0, [], 0, 0, 0
    for d in rec.get("races") or []:
        mg = d.get("margin13")
        if not isinstance(mg, dict) or "go" not in mg: continue
        if d.get("model") == "noex": continue
        go = dict(current13=d.get("state") == "bet", margin13=bool(mg.get("go")))
        if not any(go.values()): continue
        if not d.get("result") or d.get("tri_pay") is None: pending += 1; continue
        days.add(d["day"]); pay = float(d["tri_pay"]); h = {}
        if go["current13"]: h["current13"] = add(A["current13"], d["day"], d.get("combos") or [], d.get("stakes"), d["result"], pay)
        if go["margin13"]: h["margin13"] = add(A["margin13"], d["day"], mg["combos"], mg.get("stake"), d["result"], pay)
        if go["current13"] and go["margin13"]:
            same += 1; a_, b_ = d["result"] in (d.get("combos") or []), d["result"] in mg["combos"]
            gained += int(b_ and not a_); lost += int(a_ and not b_)
        recent.append(dict(day=d["day"], venue=d.get("venue"), rno=d.get("rno"), result=d["result"], pay=pay, **h))
    nd = len(days)
    out = dict(updated=dt.date.today().isoformat(), days=nd, races_pending=pending, **{k: fin(v, nd) for k, v in A.items()},
               same_races=same, hits_gained=gained, hits_lost=lost, recent=recent[-60:],
               note="今の本番（13点）と、本番の確率を過去の着差で補正した13点（確率の5乗に比例・3,600円・線は本番と同じ）の同じ期間での比較。"
                    "回収率は実際の金額で計算（roi_flat は1点100円ずつの場合）。締切前の最後の記録で数える。お金は使わない記録")
    rec["margin13"] = out
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "recent"}, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
