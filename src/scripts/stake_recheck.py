"""回収率改善の検証（月次）。スナップショットに残った「締切5分前ごろ」のオッズだけを使う（締切時オッズは使わない＝情報の漏れなし）。

  python src/scripts/stake_recheck.py            # レポートだけ
  python src/scripts/stake_recheck.py --apply    # はっきり良くなった方式があれば本番設定に入れる

対象：このサイトが実際に予想を出したレース（work/live_log.jsonl の state=bet、締切前の最後の判定）で、結果が出ていて、
      スナップショットに締切前のオッズがあるもの。合計100R未満なら比較しない（「データ不足（今○R）」）。

比べる方式（予算は1レース2,400円が基準）
  1. 金額配分：均等／確率比例／払戻をそろえる（今）／期待値比例
  2. 割で見送る：各買い目の割＝モデルの確率×オッズ。レースの割（今の配分で買った場合の期待払戻÷投資）が基準未満なら見送り
  3. 割の悪い買い目の金額を落とす：割が1未満の買い目の金額を κ 倍（κ=0, 0.25, 0.5）
  4. レースごとに総額を変える：総額 ∝ 自信度^α × レースの割^β。対象レース全体の合計は「2,400円×レース数」にそろえる
条件（基準値・κ・α・β）は前半のレースで決め、後半のレースで評価する（時系列で半分に分ける）。
採用ルール：後半で回収率が今の方式より2.0ポイント以上高く、的中率が1.0ポイント以上は下がらず、前半でも回収率が上がっている場合だけ。
"""
import argparse, datetime as dt, gzip, json, math, os, sys
import numpy as np
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import reconcile
W = f"{ROOT}/work"; MIN_RACES = 100; BUDGET = 2400
import livelog  # 記録は日ごとのファイルに分けてある（2026-12-06）。古い日→今日の順に読む

def mins(hhmm): h, m = map(int, hhmm.split(":")); return h * 60 + m

def wilson(k, n, z=1.96):
    if not n: return (None, None)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)

def snapshot_odds(day, jcd, rno, deadline):
    f = f"{ROOT}/snapshots/{day[:4]}/{day[5:7]}/{day.replace('-', '')}.jsonl.gz"
    if not os.path.exists(f): return None
    best = None
    for line in gzip.open(f, "rt", encoding="utf-8"):
        r = json.loads(line)
        if r["jcd"] != jcd or r["rno"] != rno or not r.get("odds3t"): continue
        before = mins(deadline) - mins(r["at"])
        if before < 1: continue                      # 締切1分前より後の取得は使わない（買えない）
        sc = abs(before - 5)
        if best is None or sc < best[0]: best = (sc, r["odds3t"])
    return best[1] if best else None

def base_w(p, o, scheme):
    if scheme == "equal": return np.ones_like(p)
    if scheme == "prob": return p.copy()
    if scheme == "inv_odds": return 1 / o if not np.isnan(o).any() else p.copy()
    if scheme == "ev": return p * o if not np.isnan(o).any() else p.copy()

def stake(p, o, scheme="inv_odds", budget=BUDGET, kappa=None):
    w = base_w(p, o, scheme); a = np.maximum(100, np.round(budget * w / w.sum() / 100) * 100)
    if kappa is not None and not np.isnan(o).any():
        a = np.where(p * o < 1, np.round(a * kappa / 100) * 100, a)
    return a

def race_value(p, o, scheme="inv_odds"):
    if np.isnan(o).any(): return float("nan")
    a = stake(p, o, scheme); return float((p * a * o).sum() / a.sum())

def evaluate(rows, f):
    """f(row) -> 金額の配列（None なら見送り）。的中率・95%区間・回収率を返す。"""
    n = k = 0; inv = ret = 0.0
    for r in rows:
        a = f(r)
        if a is None or a.sum() <= 0: continue
        n += 1; inv += a.sum()
        hit = [x for c, x in zip(r["combos"], a) if c == r["tri"] and x > 0]
        if hit: k += 1; ret += hit[0] / 100 * r["tri_pay"]
    lo, hi = wilson(k, n)
    return dict(races=n, hit=k / n if n else None, lo=lo, hi=hi, roi=ret / inv if inv else None)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--apply", action="store_true"); a = ap.parse_args()
    cfg = json.load(open(f"{W}/engine_config.json"))
    last = {}
    for line in livelog.lines("live_log"):
        d = json.loads(line); last[(d["day"], d["jcd"], d["rno"])] = d
    res_cache, rows = {}, []
    for d in sorted(last.values(), key=lambda x: (x["day"], x.get("deadline") or "")):
        if d["state"] != "bet" or not d.get("probs") or not d.get("deadline"): continue
        if d["day"] not in res_cache: res_cache[d["day"]] = reconcile.k_results(d["day"])
        R = res_cache[d["day"]]
        if not R or (d["jcd"], d["rno"]) not in R or not R[(d["jcd"], d["rno"])]["tri"]: continue
        od = snapshot_odds(d["day"], d["jcd"], d["rno"], d["deadline"])
        if not od: continue
        rr = R[(d["jcd"], d["rno"])]
        rows.append(dict(day=d["day"], combos=d["combos"], p=np.array(d["probs"], float), conf=d.get("conf") or 0,
                         o=np.array([od.get(c) or np.nan for c in d["combos"]], float), tri=rr["tri"], tri_pay=rr["tri_pay"]))
    rep = dict(checked_at=dt.datetime.now().isoformat(timespec="minutes"), races=len(rows), required=MIN_RACES,
               current=dict(stake=cfg.get("stake", "inv_odds"), value_skip=cfg.get("value_skip"), value_down=cfg.get("value_down"),
                            budget_alpha=cfg.get("budget_alpha"), budget_beta=cfg.get("budget_beta")))
    os.makedirs(f"{ROOT}/reports", exist_ok=True)
    if len(rows) < MIN_RACES:
        rep["status"] = f"データ不足（今{len(rows)}R／{MIN_RACES}R）。比較していません"
        json.dump(rep, open(f"{ROOT}/reports/stake_recheck_latest.json", "w"), ensure_ascii=False, indent=1, default=float)
        print(rep["status"]); return
    half = len(rows) // 2; A, B = rows[:half], rows[half:]
    for r in rows: r["v"] = race_value(r["p"], r["o"])
    cur = lambda r: stake(r["p"], r["o"], "inv_odds")
    cands = {}
    # 1. 配分
    for s, name in (("equal", "均等"), ("prob", "確率比例"), ("inv_odds", "払戻をそろえる（今）"), ("ev", "期待値比例")):
        cands[f"配分：{name}"] = (lambda s: (lambda r: stake(r["p"], r["o"], s)))(s), dict(stake=s)
    # 2. 割で見送る（基準を前半で決める）
    best = max(((evaluate(A, (lambda t: lambda r: None if r["v"] < t else cur(r))(t))["roi"] or 0, t) for t in np.arange(0.6, 1.31, 0.05)
                if evaluate(A, (lambda t: lambda r: None if r["v"] < t else cur(r))(t))["races"] >= 30), default=(0, None))
    if best[1] is not None:
        t = round(float(best[1]), 2); cands[f"割で見送る（レースの割 {t} 未満）"] = (lambda r, t=t: None if r["v"] < t else cur(r)), dict(value_skip=t)
    # 3. 割の悪い買い目の金額を落とす
    kb = max(((evaluate(A, (lambda k: lambda r: stake(r["p"], r["o"], "inv_odds", kappa=k))(k))["roi"] or 0, k) for k in (0.0, 0.25, 0.5)))
    cands[f"割1未満の買い目を{kb[1]}倍"] = (lambda r, k=kb[1]: stake(r["p"], r["o"], "inv_odds", kappa=k)), dict(value_down=kb[1])
    # 4. レースごとに総額を変える（合計はそろえる）
    def var_budget(part, al, be):
        g = np.array([max(r["conf"], 1e-6) ** al * max(r["v"] if not math.isnan(r["v"]) else 1, 1e-6) ** be for r in part]); g = g / g.mean()
        m = {id(r): gi for r, gi in zip(part, g)}
        return lambda r: stake(r["p"], r["o"], "inv_odds", budget=BUDGET * m[id(r)])
    ab = max(((evaluate(A, var_budget(A, al, be))["roi"] or 0, al, be) for al in (0, 1, 2, 4) for be in (0, 1, 2) if (al, be) != (0, 0)))
    cands[f"総額を変える（自信度^{ab[1]}×割^{ab[2]}）"] = ("VAR", dict(budget_alpha=ab[1], budget_beta=ab[2]))
    out = {}
    base_A, base_B = evaluate(A, cur), evaluate(B, cur)
    for name, (f, setting) in cands.items():
        fa = var_budget(A, setting["budget_alpha"], setting["budget_beta"]) if f == "VAR" else f
        fb = var_budget(B, setting["budget_alpha"], setting["budget_beta"]) if f == "VAR" else f
        ea, eb = evaluate(A, fa), evaluate(B, fb)
        ok = (eb["roi"] is not None and ea["roi"] is not None and eb["races"] >= 30 and
              (eb["roi"] - base_B["roi"]) * 100 >= 2.0 and (eb["hit"] - base_B["hit"]) * 100 >= -1.0 and ea["roi"] > base_A["roi"])
        out[name] = dict(setting=setting, first_half=ea, second_half=eb, adopt=bool(ok and "（今）" not in name))
    rep["results"] = out; rep["baseline_second_half"] = base_B
    adopt = [k for k, v in out.items() if v["adopt"]]
    best_name = max(adopt, key=lambda k: out[k]["second_half"]["roi"]) if adopt else None
    rep["status"] = (f"採用：{best_name}（後半 回収率 {base_B['roi']*100:.1f}%→{out[best_name]['second_half']['roi']*100:.1f}%）" if best_name
                     else f"はっきり良くなる方式なし（今の方式 後半 回収率 {base_B['roi']*100:.1f}%）。現状のまま")
    if a.apply and best_name:
        cfg.update(out[best_name]["setting"])
        st = out[best_name]["setting"]
        if "budget_alpha" in st:   # 総額の倍率の基準（全対象レースでの平均）を保存。本番は 倍率 = g ÷ この値
            cfg["budget_g_mean"] = float(np.mean([max(r["conf"], 1e-6) ** st["budget_alpha"] * max(r["v"] if not math.isnan(r["v"]) else 1, 1e-6) ** st["budget_beta"] for r in rows]))
        major, minor = cfg["version"].split("."); cfg["version"] = f"{major}.{int(minor) + 1}"
        json.dump(cfg, open(f"{W}/engine_config.json", "w"), ensure_ascii=False, indent=1)
        v = json.load(open(f"{W}/versions.json"))
        v.append(dict(version=cfg["version"], date=dt.date.today().isoformat(), note=f"回収率改善の検証（締切5分前ごろのオッズ、{len(rows)}R）で {rep['status']}"))
        json.dump(v, open(f"{W}/versions.json", "w"), ensure_ascii=False, indent=1)
    json.dump(rep, open(f"{ROOT}/reports/stake_recheck_latest.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(rep["status"])

if __name__ == "__main__":
    main()
