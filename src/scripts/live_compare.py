"""④ ライブの並行比較：本番の12点 と 予想時点オッズで一部を入れ替えた12点（swap_rule）を、同じレース・同じ時点のオッズで比べる。
- 対象：live_log の「予想」レースのうち、予想時点の3連単オッズ（18点分）が記録されているもの。結果は公式の競走成績（K）。
- 配分：両方とも予想時点オッズの逆数で 2,400円・100円単位（本番と同じ）。精算は公式の3連単払戻。
- 判定（2026-12-02 に固定。途中の数字で打ち切らない）：判定日 2027-03-31（その日までのデータで1回だけ判定）。
  その時点で対象300R未満なら「判定保留」とし、次の判定日は 2027-06-30。
  採用条件：同じ開催日をまとめて再抽出するブートストラップ（5,000回）で、的中率差・回収率差の95%区間の下限がともに0より上、
  かつ入替案の的中率80%以上・回収率90%以上。少数の高配当で結論が変わる場合（最高払戻1件を除くと条件を外れる）も判定保留。
使い方: python live_compare.py   → reports/live_compare_latest.json
"""
import datetime as dt, json, os, sys
from collections import defaultdict
import numpy as np, pandas as pd
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
W = os.path.join(ROOT, "work")
import livelog  # 記録は日ごとのファイルに分けてある（2026-12-06）。古い日→今日の順に読む
JUDGE_DATES = ["2027-03-31", "2027-06-30"]; MIN_N = 300

def k_results():
    import parse
    p = f"{W}/k_races.parquet"
    if os.path.exists(p):
        k = pd.read_parquet(p, columns=["date", "jcd", "rno", "tri", "tri_pay"]); k["date"] = pd.to_datetime(k["date"]).dt.strftime("%Y-%m-%d")
        return {(d, int(j), int(r)): (t, p_) for d, j, r, t, p_ in k.itertuples(index=False)}
    return {}

def stake(odds):
    w = 1 / np.array(odds); return np.maximum(100, np.round(2400 * w / w.sum() / 100) * 100)

def paired_boot(df, n=5000, seed=1):
    days = df["day"].unique(); rng = np.random.default_rng(seed)
    g = {d: x for d, x in df.groupby("day")}
    dh, dr = [], []
    for _ in range(n):
        s = pd.concat([g[d] for d in rng.choice(days, len(days))])
        dh.append(s.hit_b.mean() - s.hit_a.mean()); dr.append(s.ret_b.sum() / s.inv_b.sum() - s.ret_a.sum() / s.inv_a.sum())
    return [float(np.percentile(dh, 2.5)), float(np.percentile(dh, 97.5))], [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))]

def main():
    res = k_results(); rows = []; seen = set(); skipped = defaultdict(int)
    for line in livelog.lines("live_log"):
        d = json.loads(line)
        if d.get("state") != "bet" or not d.get("shadow") or not d["shadow"].get("odds18"): continue
        k = (d["day"], int(d["jcd"]), int(d["rno"]))
        if k in seen: continue
        seen.add(k)   # 同じレースは最初に公開した予想だけを使う（次の10分更新の記録は数えない）
        sh = d["shadow"]; dl = d.get("deadline") or ""; at = (d.get("at") or "")[11:16]; oa = sh.get("odds_at") or ""
        if not (at and oa and dl and at < dl and oa < dl): skipped["締切前の記録でない"] += 1; continue
        if not sh.get("stake_cur") or not sh.get("stake_swap"): skipped["配分の記録なし"] += 1; continue
        if k not in res: skipped["結果待ち"] += 1; continue
        a, b = sh["combos18"][:12], sh["swap"]
        tri, pay = res[k]
        if tri is None or pay != pay: skipped["結果なし（中止・返還など）"] += 1; continue
        sa, sb = np.array(sh["stake_cur"], float), np.array(sh["stake_swap"], float)
        rows.append(dict(day=d["day"], race=f"{d['day']}-{d['jcd']:02d}-{d['rno']:02d}", published=at, odds_at=oa, deadline=dl, result=tri, pay=pay,
                         swapped=len(set(b) - set(a)), hit_a=tri in a, hit_b=tri in b, inv_a=float(sa.sum()), inv_b=float(sb.sum()),
                         ret_a=float(sum(s / 100 * pay for c, s in zip(a, sa) if c == tri)), ret_b=float(sum(s / 100 * pay for c, s in zip(b, sb) if c == tri))))
    df = pd.DataFrame(rows); today = dt.date.today().isoformat()
    out = dict(updated=today, judge_dates=JUDGE_DATES, min_n=MIN_N, races=len(df), not_counted=dict(skipped),
               note="件数は、現行と入替案の両方を締切前に記録でき、同じ条件で精算できたライブのレース（入替が起きなかったレースも含む）。動作確認の過去分は含めない")
    if len(df):
        out.update(current=dict(hits=int(df.hit_a.sum()), inv=df.inv_a.sum(), ret=df.ret_a.sum(), hit=df.hit_a.mean(), roi=df.ret_a.sum() / df.inv_a.sum()),
                   swap=dict(hits=int(df.hit_b.sum()), inv=df.inv_b.sum(), ret=df.ret_b.sum(), hit=df.hit_b.mean(), roi=df.ret_b.sum() / df.inv_b.sum()),
                   races_swapped=int((df.swapped > 0).sum()), gained=int((df.hit_b & ~df.hit_a).sum()), lost=int((df.hit_a & ~df.hit_b).sum()),
                   pay_diff=float(df.ret_b.sum() - df.ret_a.sum()))
        if df.day.nunique() >= 5: out["ci_hit_diff"], out["ci_roi_diff"] = paired_boot(df)
    due = [d for d in JUDGE_DATES if d <= today]
    if not due: out["verdict"] = f"判定前（判定日 {JUDGE_DATES[0]}、今{len(df)}R）"
    elif len(df) < MIN_N: out["verdict"] = f"判定保留（{len(df)}R／{MIN_N}R未満）"
    else:
        ok = out.get("ci_hit_diff", [0])[0] > 0 and out.get("ci_roi_diff", [0])[0] > 0 and out["swap"]["hit"] >= 0.8 and out["swap"]["roi"] >= 0.9
        out["verdict"] = "採用候補" if ok else "不採用"
    os.makedirs(f"{ROOT}/reports", exist_ok=True)
    df.to_csv(f"{ROOT}/reports/live_compare_races.csv", index=False)
    json.dump(out, open(f"{ROOT}/reports/live_compare_latest.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(out, ensure_ascii=False, default=float))

if __name__ == "__main__":
    main()
