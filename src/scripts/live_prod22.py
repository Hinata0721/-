"""20R版に切り替えた後（2026-12-22〜）の本番と、切り替える前の本番（v2.2：混ぜた形・線0.7546・確率の5乗・3,600円）を、同じ期間で比べる並行記録
（2026-12-21 ユーザーの決定「切り替えて」。表示・購入には使わない。悪ければ engine_config.json の "switch2" を消して戻せるように）。
- 本番（20R版）：state が bet・実際に出した金額（live_log の stakes）
- v2.2：predict.py が item["prod22"] に残したもの（go が真なら買う。combos と stake）
- 対象：prod22 が記録された日から。各レースの締切前の最後の記録（reconcile と同じ）。結果・払戻は公式の3連単
出力：work/live_record.json の "prod22"（reconcile の後に実行）"""
import datetime as dt, json, os
from live_rec_v3 import acc, add, fin
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")

def main():
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    A = dict(current13=acc(), prod22=acc())
    days, pending, recent, same, gained, lost, fb = set(), 0, [], 0, 0, 0, 0
    for d in rec.get("races") or []:
        mg = d.get("prod22")
        if not isinstance(mg, dict) or "go" not in mg: continue
        if d.get("model") == "noex": continue
        go = dict(current13=d.get("state") == "bet", prod22=bool(mg.get("go")))
        if not any(go.values()): continue
        if not d.get("result") or d.get("tri_pay") is None: pending += 1; continue
        days.add(d["day"]); pay = float(d["tri_pay"]); h = {}
        if go["current13"]:
            h["current13"] = add(A["current13"], d["day"], d.get("combos") or [], d.get("stakes"), d["result"], pay)
            fb += int(d.get("engine20") != "pool20")
        if go["prod22"]: h["prod22"] = add(A["prod22"], d["day"], mg["combos"], mg.get("stake"), d["result"], pay)
        if go["current13"] and go["prod22"]:
            same += 1; a_, b_ = d["result"] in (d.get("combos") or []), d["result"] in mg["combos"]
            gained += int(a_ and not b_); lost += int(b_ and not a_)
        recent.append(dict(day=d["day"], venue=d.get("venue"), rno=d.get("rno"), result=d["result"], pay=pay, **h))
    nd = len(days)
    out = dict(updated=dt.date.today().isoformat(), days=nd, races_pending=pending, **{k: fin(v, nd) for k, v in A.items()},
               same_races=same, hits_gained=gained, hits_lost=lost, fallback_races=fb, recent=recent[-60:],
               note="本番（2026-12-22〜 20R版の13点）と、切り替える前の本番 v2.2（混ぜた形の13点・線0.7546・確率の5乗・3,600円）の同じ期間での比較。"
                    "hits_gained は本番だけが当てた数、hits_lost は v2.2 だけが当てた数。fallback_races は Trio20 が出せず v2.2 と同じ判定で買った本番のレース。"
                    "回収率は実際の金額で計算。締切前の最後の記録で数える。お金は使わない記録")
    rec["prod22"] = out
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "recent"}, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
