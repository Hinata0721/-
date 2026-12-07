"""今の本番（13点）・改良形（rec_v3）と、3連単の連鎖モデル（chain_v1：13点と20点）を、同じ期間・同じ見送り条件で比べる並行記録
（2026-12-08〜。表示・購入には使わない）。
- 本番：state が bet・実際に出した金額（live_log の stakes。1レース3,600円）
- 連鎖13点・連鎖20点：predict.py が item["chain"] の n13・n20 に残したもの（go が真なら買う。combos と stake）。src/scripts/chain_v1.py
- 対象：chain が記録された日から。各レースの締切前の最後の記録（reconcile と同じ）。結果・払戻は公式の3連単
出力：work/live_record.json の "chain"（reconcile の後に実行）"""
import datetime as dt, json, os
from live_rec_v3 import acc, add, fin
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")

def main():
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    A = dict(current13=acc(), rec_v3=acc(), chain13=acc(), chain20=acc())
    days, pending, recent = set(), 0, []
    for d in rec.get("races") or []:
        ch = d.get("chain")
        if not isinstance(ch, dict) or "n13" not in ch: continue
        if d.get("model") == "noex": continue
        rv = d.get("rec_v3") if isinstance(d.get("rec_v3"), dict) else {}
        go = dict(current13=d.get("state") == "bet", rec_v3=bool(rv.get("go")),
                  chain13=bool(ch["n13"].get("go")), chain20=bool(ch["n20"].get("go")))
        if not any(go.values()): continue
        if not d.get("result") or d.get("tri_pay") is None: pending += 1; continue
        days.add(d["day"]); pay = float(d["tri_pay"]); h = {}
        if go["current13"]: h["current13"] = add(A["current13"], d["day"], d.get("combos") or [], d.get("stakes"), d["result"], pay)
        if go["rec_v3"]: h["rec_v3"] = add(A["rec_v3"], d["day"], rv["combos"], rv.get("stake"), d["result"], pay)
        for n in ("13", "20"):
            if go["chain" + n]: h["chain" + n] = add(A["chain" + n], d["day"], ch["n" + n]["combos"], ch["n" + n].get("stake"), d["result"], pay)
        recent.append(dict(day=d["day"], venue=d.get("venue"), rno=d.get("rno"), result=d["result"], pay=pay, **h))
    nd = len(days)
    out = dict(updated=dt.date.today().isoformat(), days=nd, races_pending=pending, **{k: fin(v, nd) for k, v in A.items()}, recent=recent[-60:],
               note="今の本番（13点）・改良形（13点）と、連鎖モデル（13点・20点。確率の5乗に比例・3,600円）の同じ期間での比較。"
                    "回収率は実際の金額で計算（roi_flat は1点100円ずつの場合）。締切前の最後の記録で数える。予想は学習に使わない")
    rec["chain"] = out
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "recent"}, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
