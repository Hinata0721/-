"""今の本番（13点・確率の2乗に比例する金額）と、3連単の改良形（rec_v3：補正した確率の上位13点・確率の5乗に比例する金額）を、
同じ期間・同じ見送り条件で比べる並行記録（2026-12-07〜。表示・購入には使わない。2週間ほど並べて比べる）。
- 本番：state が bet・実際に出した金額（live_log の stakes。1レース3,600円）
- 改良形：predict.py が item["rec_v3"] に残したもの（go が真なら買う。combos と stake）。src/scripts/rec_v3.py
- 対象：rec_v3 が記録された日から。各レースの締切前の最後の記録（reconcile と同じ）。結果・払戻は公式の3連単
出力：work/live_record.json の "rec_v3"（reconcile の後に実行）"""
import datetime as dt, json, os
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")

def acc():
    return dict(races=0, hits=0, inv=0.0, ret=0.0, inv_flat=0.0, ret_flat=0.0, days=set())

def add(a, day, combos, stakes, result, pay):
    if not stakes or len(stakes) != len(combos): stakes = [100] * len(combos)
    hit = result in combos
    a["races"] += 1; a["hits"] += int(hit); a["days"].add(day)
    a["inv"] += sum(stakes); a["inv_flat"] += 100 * len(combos)
    if hit:
        a["ret"] += stakes[combos.index(result)] * pay / 100; a["ret_flat"] += pay
    return hit

def fin(a, ndays):
    n = a.pop("days"); r = a["races"]
    a.update(hit=a["hits"] / r if r else None, roi=a["ret"] / a["inv"] if a["inv"] else None,
             roi_flat=a["ret_flat"] / a["inv_flat"] if a["inv_flat"] else None, per_day=r / ndays if ndays else None)
    return a

def main():
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    cur, prv, both = acc(), acc(), dict(races=0, cur_only=0, prev_only=0)
    days, pending, recent = set(), 0, []
    for d in rec.get("races") or []:
        pv = d.get("rec_v3")
        if not isinstance(pv, dict) or "go" not in pv: continue
        if d.get("model") == "noex": continue
        go_c, go_p = d.get("state") == "bet", bool(pv.get("go"))
        if not (go_c or go_p): continue
        if not d.get("result") or d.get("tri_pay") is None: pending += 1; continue
        days.add(d["day"]); pay = float(d["tri_pay"]); hc = hp = None
        if go_c: hc = add(cur, d["day"], d.get("combos") or [], d.get("stakes"), d["result"], pay)
        if go_p: hp = add(prv, d["day"], pv["combos"], pv.get("stake"), d["result"], pay)
        both["races"] += int(go_c and go_p); both["cur_only"] += int(go_c and not go_p); both["prev_only"] += int(go_p and not go_c)
        recent.append(dict(day=d["day"], venue=d.get("venue"), rno=d.get("rno"), result=d["result"], pay=pay, cur=hc, rec_v3=hp))
    nd = len(days)
    out = dict(updated=dt.date.today().isoformat(), days=nd, races_pending=pending, current13=fin(cur, nd), rec_v3=fin(prv, nd),
               overlap=dict(both=both["races"], current_only=both["cur_only"], rec_v3_only=both["prev_only"]), recent=recent[-60:],
               note="今の本番（13点・確率の2乗に比例・3,600円）と、改良形（補正した上位13点・確率の5乗に比例・3,600円）の同じ期間での比較。"
                    "回収率は実際の金額で計算（roi_flat は1点100円ずつの場合）。締切前の最後の記録で数える。予想は学習に使わない")
    rec["rec_v3"] = out
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "recent"}, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
