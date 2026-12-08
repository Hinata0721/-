import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""Match logged live predictions with official results (K file) and update the live record.

Every run of predict.py appends its 'bet' and 'skip' decisions to work/live_log.jsonl (one decision per race,
the last one before 締切 wins). This script downloads the K file for each logged day, records hit/payout,
and aggregates by venue and confidence bin.
"""
import json, os, subprocess, sys
from collections import defaultdict
sys.path.insert(0, ROOT + "/src/scripts")
import parse

W = ROOT + "/work"
import livelog  # 記録は日ごとのファイルに分けてある（2026-12-06）。古い日→今日の順に読む
LOG = f"{W}/live_log.jsonl"
try:
    CFG_THR = json.load(open(f"{W}/engine_config.json"))["thr"]
except Exception:
    CFG_THR = 0.7

def k_results(day):
    import datetime as _dt
    if day >= _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=9))).strftime("%Y-%m-%d"):
        return None  # results file is complete only after the day ends
    fn = ROOT + f"/raw/K/k{day[2:4]}{day[5:7]}{day[8:10]}.lzh"
    if not os.path.exists(fn):
        r = subprocess.run(["curl", "-s", "-f", "-o", fn, f"https://www1.mbrace.or.jp/od2/K/{day[:4]}{day[5:7]}/k{day[2:4]}{day[5:7]}{day[8:10]}.lzh"])
        if r.returncode != 0:
            if os.path.exists(fn): os.remove(fn)
            return None
    races, _ = parse.parse_k(fn)
    return {(r["jcd"], r["rno"]): r for r in races}

def main():
    if not os.path.exists(LOG) and not livelog.day_files("live_log"):
        json.dump(dict(races=[], summary=None), open(f"{W}/live_record.json", "w")); return
    last = {}
    for line in livelog.lines("live_log"):
        d = json.loads(line); last[(d["day"], d["jcd"], d["rno"])] = d
    days = sorted({k[0] for k in last})
    res = {d: k_results(d) for d in days}
    # K ファイルがまだない日（当日など）は、公式の結果ページから取った結果を使う（2026-12-03。翌日まで結果待ちのままだったため）
    try:
        import day_results
        day_results.update(last, {d for d, r in res.items() if r})
        for d in days:
            if not res.get(d): res[d] = day_results.results(d) or None
    except Exception as e_:
        print("WARN day_results", e_)
    out = []
    for (day, jcd, rno), d in sorted(last.items()):
        R = res.get(day)
        if not R or (jcd, rno) not in R or R[(jcd, rno)]["tri"] is None:
            d["result"] = None
        else:
            r = R[(jcd, rno)]
            d["result"] = r["tri"]; d["tri_pay"] = r["tri_pay"]
            d["hit"] = r["tri"] in d.get("combos", [])
        out.append(d)
    bets = [d for d in out if d["state"] == "bet" and d.get("result")]
    n = len(bets); k = sum(d["hit"] for d in bets)
    inv = sum(100 * len(d["combos"]) for d in bets); pay = sum(d["tri_pay"] for d in bets if d["hit"])
    # 実際の金額での回収率（2026-12-08〜。記録に金額 stakes があるレースはその金額、ないレースは100円ずつ）。
    # 上の inv／pay（100円ずつ）は場ごとの絞り込みの判定にも使っているので変えない
    def _stk(d):
        s_ = d.get("stakes")
        return s_ if s_ and len(s_) == len(d["combos"]) else [100] * len(d["combos"])
    inv_s = sum(sum(_stk(d)) for d in bets)
    pay_s = sum(_stk(d)[d["combos"].index(d["result"])] / 100 * d["tri_pay"] for d in bets if d["hit"])
    by_v = defaultdict(lambda: [0, 0, 0, 0])
    for d in bets:
        v = by_v[d["venue"]]; v[0] += 1; v[1] += d["hit"]; v[2] += 100 * len(d["combos"]); v[3] += d["tri_pay"] if d["hit"] else 0
    by_c = defaultdict(lambda: [0, 0, 0, 0])
    miss = defaultdict(int)
    for d in bets:
        c = d.get("conf") or 0
        b = "75%以上" if c >= .75 else ("72〜75%" if c >= .72 else ("70〜72%" if c >= .70 else "70%未満"))
        v = by_c[b]; v[0] += 1; v[1] += d["hit"]; v[2] += 100 * len(d["combos"]); v[3] += d["tri_pay"] if d["hit"] else 0
        if not d["hit"]:
            axis = d["combos"][0].split("-")[0] if d["combos"] else None
            r1, r2, r3 = d["result"].split("-")
            if r1 != axis: miss["軸艇が1着を逃した"] += 1
            elif not any(c.startswith(f"{r1}-{r2}-") for c in d["combos"]): miss["2着が買い目外"] += 1
            else: miss["3着が買い目外"] += 1
    # 見送りの検証：見送ったレースの12点が当たっていたか（＝見送りで逃した）、外れていたか（＝見送って正解）
    def skip_cat(d):
        if d.get("skip_kind") == "noex": return "展示が出ないまま締切（展示なしの予想）"
        if d.get("skip_kind") == "fetchfail": return "取得失敗のまま締切（展示なしの予想）"
        if d.get("skip_kind") == "data": return "データ不足"
        if d.get("skip_kind") == "value": return "割が悪い"
        rs = "／".join(d.get("skip_reason") or [])
        if "レース選びの点数" in rs:
            return "レース選びの点数が基準に届かない"
        if "自信度" in rs:
            c = d.get("conf") or 0
            return "自信度不足（基準まで3ポイント以内）" if c >= CFG_THR - 0.03 else "自信度不足（基準より3ポイント以上低い）"
        return "直前情報の条件（進入・部品交換・風・場の成績）"
    sk = defaultdict(lambda: dict(n=0, would_hit=0, would_pay=0, big=0, inv=0))
    for d in out:
        if d["state"] != "skip" or not d.get("result") or not d.get("combos"): continue
        a = sk[skip_cat(d)]; a["n"] += 1; a["inv"] += 100 * len(d["combos"])
        if d["result"] in d["combos"]:
            a["would_hit"] += 1; a["would_pay"] += d["tri_pay"]
            if d["tri_pay"] >= 200 * len(d["combos"]): a["big"] += 1   # 買い目×100円（12点なら1,200円）の2倍以上の払戻＝大きかった
    skip_analysis = {k: dict(races=v["n"], would_hit=v["would_hit"], correct_skip=v["n"] - v["would_hit"],
                             would_hit_rate=v["would_hit"] / v["n"] if v["n"] else None,
                             would_roi_equal=v["would_pay"] / v["inv"] if v["inv"] else None, big_missed=v["big"])
                     for k, v in sk.items()}
    # 見送りレースの参考予想（おすすめではない別枠の記録）：12点を均等100円で買った場合の成績と外れ方。おすすめの成績（n/k/hit/roi）には混ぜない
    sp = [d for d in out if d["state"] == "skip" and d.get("result") and d.get("combos")]
    sp_miss = defaultdict(int)
    for d in sp:
        if d["result"] in d["combos"]: continue
        axis = d["combos"][0].split("-")[0]
        r1, r2, r3 = d["result"].split("-")
        if r1 != axis: sp_miss["軸艇が1着を逃した"] += 1
        elif not any(c.startswith(f"{r1}-{r2}-") for c in d["combos"]): sp_miss["2着が買い目外"] += 1
        else: sp_miss["3着が買い目外"] += 1
    sp_k = sum(d["result"] in d["combos"] for d in sp); sp_inv = sum(100 * len(d["combos"]) for d in sp)
    sp_pay = sum(d["tri_pay"] for d in sp if d["result"] in d["combos"])
    skip_pred = dict(n=len(sp), k=sp_k, hit=sp_k / len(sp) if sp else None, roi_equal=sp_pay / sp_inv if sp_inv else None,
                     misses=dict(sp_miss), pending=sum(1 for d in out if d["state"] == "skip" and d.get("combos") and not d.get("result")),
                     note="見送ったレースにも12点の参考予想を立てて記録（おすすめではない）。均等100円で計算。おすすめの成績には含めない。再学習には使っていない")
    big_misses_bet = sorted([dict(day=d["day"], venue=d["venue"], rno=d["rno"], result=d["result"], pay=d["tri_pay"])
                             for d in bets if not d["hit"]], key=lambda x: -x["pay"])[:10]
    summary = dict(n=n, k=k, hit=k / n if n else None, roi=pay / inv if inv else None, roi_stake=pay_s / inv_s if inv_s else None,
                   inv_stake=inv_s, misses=dict(miss),
                   skip_analysis=skip_analysis, top_payout_misses=big_misses_bet,
                   by_conf={b: dict(n=a[0], hit=a[1] / a[0], roi=a[3] / a[2]) for b, a in by_c.items()},
                   skipped=sum(1 for d in out if d["state"] == "skip"), skip_pred=skip_pred,
                   pick=(lambda pb: dict(n=len(pb), hit=sum(d["hit"] for d in pb) / len(pb) if pb else None,
                                          roi=(sum(d["tri_pay"] for d in pb if d["hit"]) / sum(100 * len(d["combos"]) for d in pb)) if pb else None))([d for d in bets if d.get("pick")]),
                   by_venue={v: dict(n=a[0], hit=a[1] / a[0], roi=a[3] / a[2]) for v, a in by_v.items()})
    json.dump(dict(races=out[-5000:], summary=summary), open(f"{W}/live_record.json", "w"), ensure_ascii=False)
    print(summary)

if __name__ == "__main__":
    main()
