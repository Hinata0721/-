"""40倍狙い3点の並行記録（2026-12-07〜。表示・購入には使わない。ユーザーの依頼「記録して」）。
- 40倍狙い3点：predict.py が item["ana40"] に残したもの（go が真なら1点100円で3点まで）
- 比べる相手：今の本番（state が bet・実際の金額）と、見送りレースの穴の参考の目（ana・1点100円）
- 対象：ana40 が記録された日から。各レースの締切前の最後の記録（reconcile と同じ）。結果・払戻は公式の3連単
出力：work/live_record.json の "ana40"（reconcile の後に実行）"""
import datetime as dt, json, os
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")

def acc():
    return dict(races=0, hits=0, inv=0.0, ret=0.0, hits_40x=0, pays=[])

def add(a, combos, stakes, result, pay):
    if not stakes or len(stakes) != len(combos): stakes = [100] * len(combos)
    hit = result in combos
    a["races"] += 1; a["hits"] += int(hit); a["inv"] += sum(stakes)
    if hit:
        a["ret"] += stakes[combos.index(result)] * pay / 100; a["pays"].append(pay); a["hits_40x"] += int(pay >= 4000)
    return hit

def fin(a, nd):
    p = a.pop("pays"); r = a["races"]
    a.update(hit=a["hits"] / r if r else None, roi=a["ret"] / a["inv"] if a["inv"] else None,
             per_day=r / nd if nd else None, avg_hit_pay=sum(p) / len(p) if p else None)
    return a

def main():
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    a40, cur, ana8 = acc(), acc(), acc()
    days, pending, recent = set(), 0, []
    for d in rec.get("races") or []:
        x = d.get("ana40")
        if not isinstance(x, dict) or "go" not in x or d.get("model") == "noex": continue
        if not d.get("result") or d.get("tri_pay") is None:
            pending += int(bool(x.get("go"))); continue
        days.add(d["day"]); pay = float(d["tri_pay"])
        if d.get("state") == "bet": add(cur, d.get("combos") or [], d.get("stakes"), d["result"], pay)
        if d.get("state") == "skip" and d.get("ana"): add(ana8, d["ana"], None, d["result"], pay)
        if x.get("go"):
            h = add(a40, x["combos"], None, d["result"], pay)
            recent.append(dict(day=d["day"], venue=d.get("venue"), rno=d.get("rno"), combos=x["combos"], result=d["result"], pay=pay, hit=h))
    nd = len(days)
    out = dict(updated=dt.date.today().isoformat(), days=nd, races_pending=pending,
               ana40=fin(a40, nd), current13=fin(cur, nd), ana8_skip=fin(ana8, nd), recent=recent[-60:],
               note="40倍狙い3点（1号艇が負ける確率0.7以上のレースで、1号艇以外が1着・確率0.2〜1.5%の目を3点、各100円）と、"
                    "今の本番（13点・実際の金額）、見送りレースの穴の参考の目（8点・各100円）の同じ期間での比較。"
                    "hits_40x は払戻4,000円以上の当たりの数。締切前の最後の記録で数える。予想は学習に使わない")
    rec["ana40"] = out
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "recent"}, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
