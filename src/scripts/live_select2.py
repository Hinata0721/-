"""⑤ ライブの並行記録：現行の見送り判定 と レース選びの二段目（select2）を、同じレース・同じ12点・同じ配分で比べる。
- 対象：live_log の各レースで締切前の最後の記録（reconcile と同じ）。select2 の記録があるものだけ。結果は公式の競走成績（K）
- 配分：両方とも予想時点オッズの逆数で 2,400円・100円単位（shadow.stake_cur、本番と同じ）。オッズがなければ100円均等で数える
- 判定は docs/DATA_SPEC.md 17 の共通の採用基準。判定日 2027-03-31（300R未満なら判定保留、次は 2027-06-30）。途中の数字で切り替えない
出力：work/live_record.json の "select2"（reconcile の後に実行）"""
import datetime as dt, json, os, sys
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
W = os.path.join(ROOT, "work")
JUDGE_DATES = ["2027-03-31", "2027-06-30"]; MIN_N = 300

def main():
    from live_compare import k_results
    res = k_results(); last = {}; logged = 0
    for line in open(f"{W}/live_log.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if not isinstance(d.get("select2"), dict) or "go" not in d["select2"]: continue
        logged += 1
        at = (d.get("at") or "")[11:16]; dl = d.get("deadline") or ""
        if not (at and dl and at < dl): continue
        last[(d["day"], int(d["jcd"]), int(d["rno"]))] = d
    tot = {n: dict(races=0, hits=0, inv=0.0, ret=0.0) for n in ("current", "select2")}
    days = set(); pending = 0
    for k, d in last.items():
        if k not in res or res[k][0] is None or res[k][1] != res[k][1]: pending += 1; continue
        tri, pay = res[k]; combos = d.get("combos") or []
        st = (d.get("shadow") or {}).get("stake_cur") or [100] * len(combos)
        inv = float(sum(st)); ret = float(sum(s / 100 * pay for c, s in zip(combos, st) if c == tri))
        days.add(k[0])
        for n, go in (("current", d.get("state") == "bet"), ("select2", d["select2"]["go"])):
            if go:
                t = tot[n]; t["races"] += 1; t["hits"] += int(tri in combos); t["inv"] += inv; t["ret"] += ret
    for t in tot.values():
        t["hit"] = t["hits"] / t["races"] if t["races"] else None; t["roi"] = t["ret"] / t["inv"] if t["inv"] else None
        t["per_day"] = t["races"] / len(days) if days else None
    today = dt.date.today().isoformat(); n2 = tot["select2"]["races"]
    due = [x for x in JUDGE_DATES if x <= today]
    verdict = f"判定前（判定日 {JUDGE_DATES[0]}、今{n2}R）" if not due else (f"判定保留（{n2}R／{MIN_N}R未満）" if n2 < MIN_N else "判定日：DATA_SPEC 17 の基準で判定")
    out = dict(updated=today, records=logged, races_settled=len(last) - pending, races_pending=pending, days=len(days),
               current=tot["current"], select2=tot["select2"], judge_dates=JUDGE_DATES, min_n=MIN_N, verdict=verdict,
               note="レース選びの二段目の並行記録。2026-12-02 にユーザーの選択で本番のおすすめに切り替えたため、それ以降は「current」と同じになる。買い目と配分は同じ。各レースの締切前の最後の記録で比べる")
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    rec["select2"] = out
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps(out, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
