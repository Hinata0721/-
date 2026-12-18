"""今の本番（13点）と、ChatGPT の独立モデル Trio20（13点）を、同じ期間で比べる並行記録
（2026-12-12〜。表示・購入には使わない。ユーザーの依頼「Trio20も記録して」）。
- 本番：state が bet・実際に出した金額（live_log の stakes。1レース3,600円）
- Trio20：predict.py が item["trio20"] に残したもの（go が真なら買う。combos と stake）。見送りは Trio20 自身の決まり（直前の風4m超・展示不足）。src/scripts/trio20.py
- 対象：trio20 が記録された日から。各レースの締切前の最後の記録（reconcile と同じ）。結果・払戻は公式の3連単
出力：work/live_record.json の "trio20"（reconcile の後に実行）"""
import datetime as dt, json, os
from live_rec_v3 import acc, add, fin
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")

def main():
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    A = dict(current13=acc(), trio20=acc())
    days, pending, recent, same, gained, lost = set(), 0, [], 0, 0, 0
    for d in rec.get("races") or []:
        mg = d.get("trio20")
        if not isinstance(mg, dict) or "go" not in mg: continue
        if d.get("model") == "noex": continue
        go = dict(current13=d.get("state") == "bet", trio20=bool(mg.get("go")))
        if not any(go.values()): continue
        if not d.get("result") or d.get("tri_pay") is None: pending += 1; continue
        days.add(d["day"]); pay = float(d["tri_pay"]); h = {}
        if go["current13"]: h["current13"] = add(A["current13"], d["day"], d.get("combos") or [], d.get("stakes"), d["result"], pay)
        if go["trio20"]: h["trio20"] = add(A["trio20"], d["day"], mg["combos"], mg.get("stake"), d["result"], pay)
        if go["current13"] and go["trio20"]:
            same += 1; a_, b_ = d["result"] in (d.get("combos") or []), d["result"] in mg["combos"]
            gained += int(b_ and not a_); lost += int(a_ and not b_)
        recent.append(dict(day=d["day"], venue=d.get("venue"), rno=d.get("rno"), result=d["result"], pay=pay, **h))
    nd = len(days)
    out = dict(updated=dt.date.today().isoformat(), days=nd, races_pending=pending, **{k: fin(v, nd) for k, v in A.items()},
               same_races=same, hits_gained=gained, hits_lost=lost, recent=recent[-60:],
               note="今の本番（13点）と、ChatGPT の独立モデル Trio20 の13点（確率の5乗に比例・3,600円・線0.7399は2025年10〜12月で1日18R）の同じ期間での比較。"
                    "回収率は実際の金額で計算（roi_flat は1点100円ずつの場合）。締切前の最後の記録で数える。お金は使わない記録")
    rec["trio20"] = out
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "recent"}, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
