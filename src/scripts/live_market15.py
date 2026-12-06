"""⑥ オッズで選ぶ形の並行記録の集計（表示・購入には使わない。2026-12-03 ユーザーの依頼で開始）
- 対象：live_log の各レースで締切前の最後の記録（reconcile と同じ）。market15 の記録があるものだけ。結果は公式の競走成績（K）
- 買い目：予想時点の3連単オッズを確率に直してモデルと掛け合わせた上位12点。配分は予想時点オッズの逆数で 2,400円・100円単位（本番と同じ）
- 比べる相手：同じ日・同じ記録の本番のおすすめ（current）
- 過去データ（締切オッズ）での見込み：検証期間 1日15R・的中80.3%・回収80.4%、テスト期間 1日18R・的中80.2%・回収79.7%
出力：work/live_record.json の "market15"（reconcile の後に実行）"""
import datetime as dt, json, os, sys
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
W = os.path.join(ROOT, "work")
import livelog  # 記録は日ごとのファイルに分けてある（2026-12-06）。古い日→今日の順に読む

def main():
    from live_compare import k_results
    res = k_results(); last = {}; logged = 0
    for line in livelog.lines("live_log"):
        d = json.loads(line)
        m = d.get("market15")
        if not isinstance(m, dict) or "go" not in m: continue
        logged += 1
        at = (d.get("at") or "")[11:16]; dl = d.get("deadline") or ""
        if not (at and dl and at < dl): continue
        last[(d["day"], int(d["jcd"]), int(d["rno"]))] = d
    tot = {n: dict(races=0, hits=0, inv=0.0, ret=0.0) for n in ("current", "market15")}
    days = set(); pending = 0; recent = []
    for k, d in sorted(last.items()):
        if k not in res or res[k][0] is None or res[k][1] != res[k][1]: pending += 1; continue
        tri, pay = res[k]; days.add(k[0])
        m = d["market15"]
        c_cur = d.get("combos") or []; s_cur = d.get("stakes") or (d.get("shadow") or {}).get("stake_cur") or [100] * len(c_cur)   # 2026-12-04〜 本番の金額（13点・確率の2乗）
        c_m = m.get("combos") or []; s_m = m.get("stake") or [100] * len(c_m)
        for n, go, cs, st in (("current", d.get("state") == "bet", c_cur, s_cur), ("market15", m["go"], c_m, s_m)):
            if not go: continue
            t = tot[n]; r = float(sum(s / 100 * pay for c, s in zip(cs, st) if c == tri))
            t["races"] += 1; t["hits"] += int(tri in cs); t["inv"] += float(sum(st)); t["ret"] += r
            if n == "market15":
                recent.append(dict(day=k[0], jcd=k[1], rno=k[2], hit=tri in cs, inv=float(sum(st)), ret=r))
    for t in tot.values():
        t["hit"] = t["hits"] / t["races"] if t["races"] else None; t["roi"] = t["ret"] / t["inv"] if t["inv"] else None
        t["per_day"] = t["races"] / len(days) if days else None
    out = dict(updated=dt.date.today().isoformat(), records=logged, races_settled=len(last) - pending, races_pending=pending,
               days=len(days), current=tot["current"], market15=tot["market15"], recent=recent[-60:],
               note="オッズで選ぶ形（1日約15Rの見込み）の並行記録。表示・購入には使わない。各レースの締切前の最後の記録で数える")
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    rec["market15"] = out
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "recent"}, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
