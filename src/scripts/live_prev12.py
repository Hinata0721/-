"""今の本番（13点・確率の2乗に比例する金額）と、2026-12-04 夕方まで本番だった形（12点・払戻をそろえる金額）を、同じレースで比べる並行記録。
- 13点：本番の判定（state が bet）・実際に出した金額（live_log の stakes。1レース3,600円・確率の2乗に比例・100円単位・最低100円）
- 12点：同じ予想の上位12点・確率の合計が 0.726191 以上で「買う」・金額は予想時点オッズの逆数に比例（2,400円・100円単位）。
  オッズが取れなかったレースは100円ずつで数える。predict.py が item["prev12"] に残したものを使う
- 対象：v2.1 以降（prev12 が記録されているレース）。各レースの締切前の最後の記録（reconcile と同じ）。結果・払戻は公式の3連単
- 1か月ほど比べて、13点のほうが悪ければ engine_config の prev12 の値に戻す
出力：work/live_record.json の "prev12"（reconcile の後に実行）"""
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
        pv = d.get("prev12")
        if not isinstance(pv, dict) or "combos" not in pv: continue
        if d.get("model") == "noex": continue
        go_c, go_p = d.get("state") == "bet", bool(pv.get("go"))
        if not (go_c or go_p): continue
        if not d.get("result") or d.get("tri_pay") is None: pending += 1; continue
        days.add(d["day"]); pay = float(d["tri_pay"]); hc = hp = None
        if go_c: hc = add(cur, d["day"], d.get("combos") or [], d.get("stakes"), d["result"], pay)
        if go_p: hp = add(prv, d["day"], pv["combos"], pv.get("stake"), d["result"], pay)
        both["races"] += int(go_c and go_p); both["cur_only"] += int(go_c and not go_p); both["prev_only"] += int(go_p and not go_c)
        recent.append(dict(day=d["day"], venue=d.get("venue"), rno=d.get("rno"), result=d["result"], pay=pay, cur=hc, prev=hp))
    nd = len(days)
    out = dict(updated=dt.date.today().isoformat(), days=nd, races_pending=pending, current13=fin(cur, nd), prev12=fin(prv, nd),
               overlap=both, recent=recent[-60:],
               note="今の本番（13点・確率の2乗に比例・3,600円）と、12/4夕方までの形（12点・払戻をそろえる・2,400円）の同じレースでの比較。"
                    "回収率は実際の金額で計算（roi_flat は1点100円ずつの場合）。締切前の最後の記録で数える")
    rec["prev12"] = out
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "recent"}, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
