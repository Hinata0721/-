"""穴専用の3連単15点の並行記録の集計（2026-12-11〜。持ち主だけ・おすすめではない・お金はかけない。13点の記録・判定には触らない）
- 対象：predict.py が item["ana15"] に残したもの（go が真なら15点を各100円で買ったことにする）。各レースの締切前の最後の記録（reconcile と同じ）
- 出力：work/live_record.json の "trial" の tracks に id "ana15" を足す（live_trial.py の後に実行。持ち主だけのページ site/owner/trial.json に出る）"""
import datetime as dt, json, os
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")
# 2026-12-12 にユーザーが「50倍狙いに切り替え」を選んだ。それより前の記録（form "x10"：10倍狙い10点＋万舟5点）は old に分けて残す
TRACK = dict(id="ana15", name="穴専用の3連単15点・50倍狙い（1日7Rほど）", K=15,
             rule="50倍以上になりそうな目10点と、万舟（100倍以上）になりそうな目5点を、穴になりそうなレースだけ各100円",
             backtest=[dict(span="2026年1〜11月", per_day=6.6, hit=0.159, roi=0.893)],
             caution="2026年1〜11月の検証では、50倍以上の当たりが12.8%、100倍以上の当たりが92本、200倍以上が6本でした（決め方は2024年7月〜2025年12月だけで決めています）。"
                     "穴を当てるための形なので、回収率は100%を下回る見込みです。")


def _tally(rows):
    t, days, k = dict(races=0, hits=0, inv=0.0, ret=0.0), set(), dict(x50=0, x10=0, x100=0, x200=0)
    for r in rows:
        if "hit" not in r: continue
        t["races"] += 1; t["hits"] += int(r["hit"]); t["inv"] += 100.0 * len(r["combos"]); t["ret"] += r["ret"]; days.add(r["day"])
        if r["hit"]:
            p = r["ret"]; k["x10"] += int(p >= 1000); k["x50"] += int(p >= 5000); k["x100"] += int(p >= 10000); k["x200"] += int(p >= 20000)
    t["hit"] = t["hits"] / t["races"] if t["races"] else None
    t["roi"] = t["ret"] / t["inv"] if t["inv"] else None
    return t, days, k


def main():
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    rows, seen = [], []
    for d in rec.get("races") or []:
        x = d.get("ana15")
        if not isinstance(x, dict) or "go" not in x: continue
        if x.get("form") == "x50": seen.append(d.get("day") or "")
        if not x.get("go") or not x.get("combos"): continue
        r = dict(day=d["day"], jcd=int(d["jcd"]), rno=int(d["rno"]), venue=d.get("venue"), deadline=d.get("deadline"),
                 combos=x["combos"], probs=x.get("probs"), odds=x.get("odds"), result=d.get("result") or None,
                 wp=[round(float(v), 3) for v in d.get("win_probs") or []] or None, form=x.get("form") or "x10")
        pay = d.get("tri_pay")
        if r["result"] and pay is not None and pay == pay:
            pay = float(pay); r["hit"] = r["result"] in r["combos"]; r["ret"] = pay if r["hit"] else 0.0
        rows.append(r)
    t, days, k = _tally([r for r in rows if r["form"] == "x50"])
    t0, _, k0 = _tally([r for r in rows if r["form"] != "x50"])
    rows.sort(key=lambda r: (r["day"], r.get("deadline") or "", r["jcd"], r["rno"]), reverse=True)
    out = dict(TRACK, start=min(seen) if seen else "2026-12-12", total=t, days=len(days), counts=k,
               pending=sum(1 for r in rows if "hit" not in r), rows=rows[:120],
               old=dict(name="10倍狙い10点＋万舟5点（2026-12-11〜12-12）", total=t0, counts=k0) if t0["races"] else None)
    if t["races"]:
        out["extra"] = (f"50倍以上の当たり {k['x50']}R（{k['x50'] / t['races'] * 100:.1f}%）・100倍以上 {k['x100']}本・200倍以上 {k['x200']}本"
                        f"・1日あたり {t['races'] / max(len(days), 1):.1f}R")
    tr = rec.setdefault("trial", dict(updated=dt.date.today().isoformat(), tracks=[], note="おすすめではなく、お金はかけない"))
    tr["tracks"] = [x for x in tr.get("tracks") or [] if x.get("id") != "ana15"] + [out]
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print("ana15", json.dumps(t, ensure_ascii=False, default=float), k, "pending", out["pending"])


if __name__ == "__main__":
    main()
