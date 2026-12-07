"""PCで作った2つの形の並行記録の集計（表示・購入には使わない。2026-12-07〜。lab/README.md）。
- ① 3連単・買い目の数をレースごとに変える形：lab.f1（buy・買い目と金額）。結果・払戻は公式の3連単（reconcile と同じ）
- ② 単勝1点＋2連複2点以内：lab.f2（buy・単勝の艇と金額・2連複の組と金額）。結果・払戻は公式の競走成績（K）の単勝・2連複
  （K ファイルが出るのは翌日なので、②は翌日に数える）
- 比べる相手：同じ期間（lab が記録されている日）の今の本番（state が bet・実際の金額）
- 各レースの締切前の最後の記録（reconcile と同じ）。予想は学習に使わない
出力：work/live_record.json の "lab"（reconcile の後に実行）"""
import datetime as dt, json, os
import pandas as pd
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")


def k_other():
    p = f"{W}/k_races.parquet"
    if not os.path.exists(p): return {}
    k = pd.read_parquet(p, columns=["date", "jcd", "rno", "tan", "tan_pay", "qui", "qui_pay"])
    k["date"] = pd.to_datetime(k["date"]).dt.strftime("%Y-%m-%d")
    return {(d, int(j), int(r)): (t, tp, q, qp) for d, j, r, t, tp, q, qp in k.itertuples(index=False)}


def acc():
    return dict(races=0, hits=0, inv=0.0, ret=0.0, inv_flat=0.0, ret_flat=0.0, plus=0, days=set())


def fin(a, ndays):
    a.pop("days"); r = a["races"]
    a.update(hit=a["hits"] / r if r else None, roi=a["ret"] / a["inv"] if a["inv"] else None,
             roi_flat=a["ret_flat"] / a["inv_flat"] if a["inv_flat"] else None, per_day=r / ndays if ndays else None,
             plus_rate=a["plus"] / r if r else None)
    return a


def tk(lst):
    out = []
    for s in lst or []:
        c, y = s.rsplit(":", 1); out.append((c, int(y)))
    return out


def main():
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    ko = k_other()
    cur, f1, f2 = acc(), acc(), acc()
    days, pend1, pend2 = set(), 0, 0
    for d in rec.get("races") or []:
        lb = d.get("lab")
        if not isinstance(lb, dict) or "f1" not in lb or d.get("model") == "noex": continue
        days.add(d["day"])
        res, pay = d.get("result"), d.get("tri_pay")
        if d.get("state") == "bet":
            if res and pay is not None:
                st = d.get("stakes") or [100] * len(d.get("combos") or [])
                cb = d.get("combos") or []; inv = sum(st); ret = st[cb.index(res)] * float(pay) / 100 if res in cb else 0.0
                cur["races"] += 1; cur["hits"] += int(res in cb); cur["inv"] += inv; cur["ret"] += ret
                cur["inv_flat"] += 100 * len(cb); cur["ret_flat"] += float(pay) if res in cb else 0.0; cur["plus"] += int(ret > inv)
        if lb["f1"].get("buy"):
            if res and pay is not None:
                t = tk(lb["f1"].get("tickets")); inv = sum(y for _, y in t)
                ret = sum(y * float(pay) / 100 for c, y in t if c == res)
                f1["races"] += 1; f1["hits"] += int(ret > 0); f1["inv"] += inv; f1["ret"] += ret
                f1["inv_flat"] += 100 * len(t); f1["ret_flat"] += float(pay) if ret > 0 else 0.0; f1["plus"] += int(ret > inv)
            else:
                pend1 += 1
        if lb["f2"].get("buy"):
            k = ko.get((d["day"], int(d["jcd"]), int(d["rno"])))
            if not k or k[0] is None or pd.isna(k[1]):
                pend2 += 1; continue
            tan, tan_pay, qui, qui_pay = k
            w = tk([lb["f2"]["win"]]) if lb["f2"].get("win") else []; q = tk(lb["f2"].get("qui"))
            inv = sum(y for _, y in w + q); ret = 0.0; ret_flat = 0.0
            for c, y in w:
                if c == str(tan): ret += y * float(tan_pay) / 100; ret_flat += float(tan_pay)
            for c, y in q:
                if qui is not None and pd.notna(qui_pay) and c.replace("=", "-") == str(qui):
                    ret += y * float(qui_pay) / 100; ret_flat += float(qui_pay)
            f2["races"] += 1; f2["hits"] += int(ret > 0); f2["inv"] += inv; f2["ret"] += ret
            f2["inv_flat"] += 100 * len(w + q); f2["ret_flat"] += ret_flat; f2["plus"] += int(ret > inv)
    nd = len(days)
    out = dict(updated=dt.date.today().isoformat(), days=nd, current13=fin(cur, nd), form1_3t_var=fin(f1, nd), form2_win_qui=fin(f2, nd),
               pending=dict(form1=pend1, form2=pend2),
               note="PCで作った2つの形（①3連単・買い目の数を変える ②単勝1点＋2連複2点以内）と今の本番の同じ期間での比較。"
                    "回収率は記録した金額で計算（roi_flat は1点100円ずつ）。②の結果は翌日の競走成績で数える。予想は学習に使わない")
    rec["lab"] = out
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps(out, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
