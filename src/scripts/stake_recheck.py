"""金額配分の再検証（仕様書14章）。スナップショットに残った「締切5分前ごろ」のオッズで配分方式を比べ直す。

  python src/scripts/stake_recheck.py            # レポートだけ
  python src/scripts/stake_recheck.py --apply    # 回収率が今の方式より上がる方式があれば切り替える

対象：このサイトが実際に予想を出したレース（work/live_log.jsonl の state=bet、締切前の最後の判定）で、結果が出ていて、
      スナップショットに締切前のオッズがあるもの。100R 未満なら比較せず「データ不足」と報告する。
"""
import argparse, datetime as dt, glob, gzip, json, os, sys
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import reconcile
W = f"{ROOT}/work"; MIN_RACES = 100; BUDGET = 2400
SCHEMES = {"equal": "均等", "prob": "確率比例", "inv_odds": "払戻をそろえる（1/オッズ比例）", "ev": "期待値比例（確率×オッズ）"}

def mins(hhmm): h, m = map(int, hhmm.split(":")); return h * 60 + m

def snapshot_odds(day, jcd, rno, deadline):
    """締切5分前に最も近い（締切より前の）取得の3連単オッズ。"""
    f = f"{ROOT}/snapshots/{day[:4]}/{day[5:7]}/{day.replace('-', '')}.jsonl.gz"
    if not os.path.exists(f): return None, None
    best = None
    for line in gzip.open(f, "rt", encoding="utf-8"):
        r = json.loads(line)
        if r["jcd"] != jcd or r["rno"] != rno or not r.get("odds3t"): continue
        before = mins(deadline) - mins(r["at"])
        if before < 0: continue
        score = abs(before - 5)
        if best is None or score < best[0]: best = (score, r["odds3t"], before)
    return (best[1], best[2]) if best else (None, None)

def amounts(probs, odds, scheme):
    import numpy as np
    p = np.array(probs, float); o = np.array([x or np.nan for x in odds], float)
    if scheme == "equal": w = np.ones_like(p)
    elif scheme == "prob": w = p
    elif scheme == "inv_odds": w = 1 / o if not np.isnan(o).any() else p
    elif scheme == "ev": w = p * o if not np.isnan(o).any() else p
    return np.maximum(100, np.round(BUDGET * w / w.sum() / 100) * 100)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--apply", action="store_true"); a = ap.parse_args()
    cfg = json.load(open(f"{W}/engine_config.json"))
    last = {}
    for line in open(f"{W}/live_log.jsonl", encoding="utf-8"):
        d = json.loads(line); last[(d["day"], d["jcd"], d["rno"])] = d
    bets = [d for d in last.values() if d["state"] == "bet" and d.get("probs") and d.get("deadline")]
    res_cache = {}
    rows = []
    for d in bets:
        if d["day"] not in res_cache: res_cache[d["day"]] = reconcile.k_results(d["day"])
        R = res_cache[d["day"]]
        if not R or (d["jcd"], d["rno"]) not in R or not R[(d["jcd"], d["rno"])]["tri"]: continue
        odds, before = snapshot_odds(d["day"], d["jcd"], d["rno"], d["deadline"])
        if not odds: continue
        rows.append((d, R[(d["jcd"], d["rno"])], [odds.get(c) for c in d["combos"]], before))
    rep = dict(checked_at=dt.datetime.now().isoformat(timespec="minutes"), races=len(rows), required=MIN_RACES, current=cfg.get("stake", "inv_odds"))
    if len(rows) < MIN_RACES:
        rep["status"] = f"データ不足（{len(rows)}R／{MIN_RACES}R）。比較していません"
    else:
        out = {}
        for s in SCHEMES:
            inv = ret = 0
            for d, r, odds, _ in rows:
                amt = amounts(d["probs"], odds, s); inv += amt.sum()
                ret += sum(x / 100 * r["tri_pay"] for c, x in zip(d["combos"], amt) if c == r["tri"])
            out[s] = dict(name=SCHEMES[s], roi=ret / inv)
        rep["results"] = out
        best = max(out, key=lambda k: out[k]["roi"])
        cur = rep["current"]
        rep["status"] = f"最も回収率が高いのは「{SCHEMES[best]}」（{out[best]['roi']*100:.1f}%）。今の方式は {out[cur]['roi']*100:.1f}%"
        rep["switch"] = bool(best != cur and out[best]["roi"] > out[cur]["roi"])
        if a.apply and rep["switch"]:
            major, minor = cfg["version"].split(".")
            cfg.update(stake=best, version=f"{major}.{int(minor) + 1}")
            json.dump(cfg, open(f"{W}/engine_config.json", "w"), ensure_ascii=False, indent=1)
            v = json.load(open(f"{W}/versions.json"))
            v.append(dict(version=cfg["version"], date=dt.date.today().isoformat(),
                          note=f"金額配分を締切5分前ごろのオッズ（{len(rows)}R）で再検証し、「{SCHEMES[best]}」に変更（回収率 {out[cur]['roi']*100:.1f}%→{out[best]['roi']*100:.1f}%）。"))
            json.dump(v, open(f"{W}/versions.json", "w"), ensure_ascii=False, indent=1)
    os.makedirs(f"{ROOT}/reports", exist_ok=True)
    json.dump(rep, open(f"{ROOT}/reports/stake_recheck_latest.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(rep["status"])

if __name__ == "__main__":
    main()
