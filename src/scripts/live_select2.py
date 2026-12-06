"""⑤ ライブの並行記録：現行の見送り判定 と レース選びの二段目（select2）を、同じレース・同じ12点・同じ配分で比べる。
- 対象：live_log の各レースで締切前の最後の記録（reconcile と同じ）。select2 の記録があるものだけ。結果は公式の競走成績（K）
- 配分：両方とも予想時点オッズの逆数で 2,400円・100円単位（shadow.stake_cur、本番と同じ）。オッズがなければ100円均等で数える
- 判定は docs/DATA_SPEC.md 17 の共通の採用基準。判定日 2027-03-31（300R未満なら判定保留、次は 2027-06-30）。途中の数字で切り替えない
出力：work/live_record.json の "select2"（reconcile の後に実行）"""
import datetime as dt, json, os, sys
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
W = os.path.join(ROOT, "work")
import livelog  # 記録は日ごとのファイルに分けてある（2026-12-06）。古い日→今日の順に読む
JUDGE_DATES = ["2027-03-31", "2027-06-30"]; MIN_N = 300

def main():
    from live_compare import k_results
    res = k_results(); last = {}; logged = 0
    for line in livelog.lines("live_log"):
        d = json.loads(line)
        if not isinstance(d.get("select2"), dict) or "go" not in d["select2"]: continue
        logged += 1
        at = (d.get("at") or "")[11:16]; dl = d.get("deadline") or ""
        if not (at and dl and at < dl): continue
        last[(d["day"], int(d["jcd"]), int(d["rno"]))] = d
    tot = {n: dict(races=0, hits=0, inv=0.0, ret=0.0) for n in ("current", "select2")}
    days = set(); pending = 0
    old_tot = {n: dict(races=0, hits=0, inv=0.0, ret=0.0) for n in ("current", "old")}
    for k, d in last.items():
        if k not in res or res[k][0] is None or res[k][1] != res[k][1]: pending += 1; continue
        tri, pay = res[k]; combos = d.get("combos") or []
        st = d.get("stakes") or (d.get("shadow") or {}).get("stake_cur") or [100] * len(combos)   # 2026-12-04〜 本番の金額（13点・確率の2乗）
        inv = float(sum(st)); ret = float(sum(s / 100 * pay for c, s in zip(combos, st) if c == tri))
        days.add(k[0])
        od = d.get("old") if isinstance(d.get("old"), dict) and d["old"].get("combos") else None
        for n, go in (("current", d.get("state") == "bet"), ("select2", d["select2"]["go"])):
            cs, st_ = (od["combos"], od.get("stake") or [100] * len(od["combos"])) if (n == "select2" and od) else (combos, st)
            if go:
                t = tot[n]; t["races"] += 1; t["hits"] += int(tri in cs); t["inv"] += float(sum(st_))
                t["ret"] += float(sum(s_ / 100 * pay for c, s_ in zip(cs, st_) if c == tri))
        if od:
            # 2026-12-04〜：本番は混ぜた形、今までのモデル（v1.7＋select2）は裏の記録。同じレースで並べる
            o_ = old_tot.setdefault("days", set()); o_.add(k[0])
            for n, go, cs, st_ in (("current", d.get("state") == "bet", combos, st), ("old", bool(od.get("go")), od["combos"], od.get("stake") or [100] * len(od["combos"]))):
                if go:
                    t = old_tot[n]; t["races"] += 1; t["hits"] += int(tri in cs); t["inv"] += float(sum(st_))
                    t["ret"] += float(sum(s_ / 100 * pay for c, s_ in zip(cs, st_) if c == tri))
    for t in tot.values():
        t["hit"] = t["hits"] / t["races"] if t["races"] else None; t["roi"] = t["ret"] / t["inv"] if t["inv"] else None
        t["per_day"] = t["races"] / len(days) if days else None
    today = dt.date.today().isoformat(); n2 = tot["select2"]["races"]
    due = [x for x in JUDGE_DATES if x <= today]
    verdict = f"判定前（判定日 {JUDGE_DATES[0]}、今{n2}R）" if not due else (f"判定保留（{n2}R／{MIN_N}R未満）" if n2 < MIN_N else "判定日：DATA_SPEC 17 の基準で判定")
    out = dict(updated=today, records=logged, races_settled=len(last) - pending, races_pending=pending, days=len(days),
               current=tot["current"], select2=tot["select2"], judge_dates=JUDGE_DATES, min_n=MIN_N, verdict=verdict,
               note="レース選びの二段目の並行記録。2026-12-02 にユーザーの選択で本番のおすすめに切り替えたため、それ以降は「current」と同じになる。2026-12-04 からは本番が混ぜた形になり、select2 側は今までのモデルの12点・配分で数える。各レースの締切前の最後の記録で比べる")
    fn = f"{W}/live_record.json"
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    rec["select2"] = out
    od_days = old_tot.pop("days", set())
    for t in old_tot.values():
        t["hit"] = t["hits"] / t["races"] if t["races"] else None; t["roi"] = t["ret"] / t["inv"] if t["inv"] else None
        t["per_day"] = t["races"] / len(od_days) if od_days else None
    rec["old_model"] = dict(updated=today, days=len(od_days), since=min(od_days) if od_days else None, current=old_tot["current"], old=old_tot["old"],
                            note="2026-12-04 から本番は混ぜた形（ニューラルネット＋LightGBM、自信度が的中80%の線以上）。今までのモデル（v1.7、レース選び select2）は裏で計算し、"
                                 "同じレースで、それぞれの12点・予想時点オッズの逆数の配分で比べる。悪ければ engine_config の engine を lgb に戻せば今までの形に戻る")
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(json.dumps(out, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
