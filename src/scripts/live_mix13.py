"""今の本番（13点）・改良形（rec_v3）・連鎖13点（chain_v1）と、連鎖＋改良形を混ぜた形（mix13）を、同じ期間・同じ見送り条件で比べる並行記録
（2026-12-08〜。表示・購入には使わない）。
- 本番：state が bet・実際に出した金額（live_log の stakes。1レース3,600円）
- 混ぜた形：predict.py が item["mix13"] に残したもの（go が真なら買う。combos と stake）。src/scripts/mix13.py
- 対象：mix13 が記録された日から。各レースの締切前の最後の記録（reconcile と同じ）。結果・払戻は公式の3連単
出力：work/live_record.json の "mix13"（reconcile の後に実行）"""
import datetime as dt, json, os
from live_rec_v3 import acc, add, fin
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")

def main():
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    A = dict(current13=acc(), rec_v3=acc(), chain13=acc(), mix13=acc())
    days, pending, recent = set(), 0, []
    for d in rec.get("races") or []:
        mx = d.get("mix13")
        if not isinstance(mx, dict) or "go" not in mx: continue
        if d.get("model") == "noex": continue
        rv = d.get("rec_v3") if isinstance(d.get("rec_v3"), dict) else {}
        ch = (d.get("chain") or {}).get("n13") if isinstance(d.get("chain"), dict) else None
        ch = ch if isinstance(ch, dict) else {}
        go = dict(current13=d.get("state") == "bet", rec_v3=bool(rv.get("go")), chain13=bool(ch.get("go")), mix13=bool(mx.get("go")))
        if not any(go.values()): continue
        if not d.get("result") or d.get("tri_pay") is None: pending += 1; continue
        days.add(d["day"]); pay = float(d["tri_pay"]); h = {}
        if go["current13"]: h["current13"] = add(A["current13"], d["day"], d.get("combos") or [], d.get("stakes"), d["result"], pay)
        if go["rec_v3"]: h["rec_v3"] = add(A["rec_v3"], d["day"], rv["combos"], rv.get("stake"), d["result"], pay)
        if go["chain13"]: h["chain13"] = add(A["chain13"], d["day"], ch["combos"], ch.get("stake"), d["result"], pay)
        if go["mix13"]: h["mix13"] = add(A["mix13"], d["day"], mx["combos"], mx.get("stake"), d["result"], pay)
        recent.append(dict(day=d["day"], venue=d.get("venue"), rno=d.get("rno"), result=d["result"], pay=pay, **h))
    nd = len(days)
    out = dict(updated=dt.date.today().isoformat(), days=nd, races_pending=pending, **{k: fin(v, nd) for k, v in A.items()}, recent=recent[-60:],
               note="今の本番（13点）・改良形・連鎖13点と、連鎖0.65＋改良形0.35を混ぜた形（13点・確率の5乗に比例・3,600円）の同じ期間での比較。"
                    "回収率は実際の金額で計算（roi_flat は1点100円ずつの場合）。締切前の最後の記録で数える。予想は学習に使わない")
    rec["mix13"] = out
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "recent"}, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
