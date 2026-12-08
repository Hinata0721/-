"""穴の1点入替2案を、サイトが実際に出した13点と比べて採点する。

使い方（リポジトリのルートで）:
  ORDINARY13_ROOT=<入力の作業ツリー> python experiments/swap1/study.py --base <入力コミット> --out <出力先>

ルールは rules.py（採点前のコミット 91fef2f9 で固定）。結果・配当は採点だけに使う。
12月7〜8日は前回すでに結果を見た日なので「分析用」、12月4〜6日は「過去分の動作確認」、
12月9日以降が「未使用日（最終検証）」。
"""
import argparse
import json
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "ordinary13")]
import common  # noqa: E402

ANALYSIS = ("2026-12-07", "2026-12-08")
FINAL_FROM = "2026-12-09"
PLANS = ("head", "third")
PLAN_NAME = {"head": "1着候補を補う", "third": "3着候補を補う"}
TIERS = common.TIERS


def load_replay(base):
    """ordinary13/logs.py を読み、版2.2の行も扱えるよう2か所だけ変えて使う。"""
    common.BASE = base
    src = (HERE.parent / "ordinary13" / "logs.py").read_text()
    a = 'if r["version"] != "2.1" or'
    b = '        return exact, detail_match'
    assert src.count(a) == 1 and src.count(b) == 1
    src = src.replace(a, 'if r["version"] not in ("2.1", "2.2") or')
    # 2.2は混ぜた確率で並べるため、保存された上位18点の並べ直しは当てはまらない。
    # 表示明細・履歴との一致と締切前の確認はそのまま必須。
    src = src.replace(b, '        if r["version"] != "2.1":\n            exact = True\n' + b)
    mod = types.ModuleType("logs22")
    mod.__file__ = str(HERE.parent / "ordinary13" / "logs.py")
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod.replay


def period(day):
    if day >= FINAL_FROM:
        return "final"
    if day in ANALYSIS:
        return "analysis"
    return "past"


def metrics(rows, key):
    n = len(rows)
    win = [r for r in rows if r[key + "_hit"]]
    ret = sum(r["tri_pay"] for r in win)
    return dict(n=n, hit=len(win), hit_pct=round(100 * len(win) / n, 2) if n else None,
                stake=1300 * n, returned=ret, roi_pct=round(100 * ret / (1300 * n), 2) if n else None)


def compare(rows, plan):
    swaps = [r for r in rows if r[plan + "_swap"]]
    gained = [r for r in swaps if r["tri"] == r[plan + "_in"]]
    lost = [r for r in swaps if r["tri"] == r[plan + "_out"]]
    out = dict(site=metrics(rows, "site"), plan=metrics(rows, plan), swaps=len(swaps),
               gained_hits=len(gained), gained_pay=sum(r["tri_pay"] for r in gained),
               lost_hits=len(lost), lost_pay=sum(r["tri_pay"] for r in lost))
    out["pay_diff"] = out["gained_pay"] - out["lost_pay"]
    won = [r for r in rows if r["site_hit"] or r[plan + "_hit"]]
    if won:
        top = min(won, key=lambda r: (-r["tri_pay"], r["day"], r["jcd"], r["rno"]))
        rest = [r for r in rows if r is not top]
        out["common_max_removed"] = [top["day"], top["jcd"], top["rno"], top["tri_pay"]]
        out["common_max"] = dict(site=metrics(rest, "site"), plan=metrics(rest, plan))
    return out


def summarize(rows):
    res = {}
    for plan in PLANS:
        res[plan] = {s: compare([r for r in rows if s == "all" or r["state"] == s], plan)
                     for s in ("all", "bet", "skip")}
        daily = []
        for day in sorted({r["day"] for r in rows}):
            for s in ("all", "bet", "skip"):
                sub = [r for r in rows if r["day"] == day and (s == "all" or r["state"] == s)]
                if sub:
                    c = compare(sub, plan)
                    daily.append(dict(day=day, state=s, n=c["site"]["n"], swaps=c["swaps"],
                                      site_hit=c["site"]["hit"], plan_hit=c["plan"]["hit"],
                                      site_roi=c["site"]["roi_pct"], plan_roi=c["plan"]["roi_pct"],
                                      pay_diff=c["pay_diff"]))
        res[plan]["daily"] = daily
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="入力の作業ツリーのコミット")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    replay = load_replay(args.base)
    import rules
    from archives import inventory
    years, cards, results = inventory()
    _, _, eligible = replay(cards, years)
    rows = []
    for k, r, _card, market in eligible:
        if k not in results or len(r["combos"]) != 13:
            continue
        tri, pay = results[k]
        site = list(r["combos"])
        row = dict(day=k[0], jcd=k[1], rno=k[2], period=period(k[0]), version=r["version"],
                   engine13=r.get("engine13") or "", grade=r.get("grade") or "", model=r.get("model"),
                   state=r["state"], at=r["at"], odds_ok=market is not None, tri=tri, tri_pay=pay,
                   site=" ".join(site), site_hit=tri in site)
        for plan in PLANS:
            new, ok, pin, pout, strength = rules.apply(plan, site, market)
            row.update({plan + "_swap": ok, plan + "_in": pin or "", plan + "_out": pout or "",
                        plan + "_strength": None if strength is None else round(float(strength), 4),
                        plan + "_hit": tri in new})
        rows.append(row)
    out = dict(input=args.base, rules=rules.RULES, counts={f"{p} 版{v}": n for (p, v), n in sorted(Counter((r["period"], r["version"]) for r in rows).items())})
    for per in ("past", "analysis", "final"):
        sub = [r for r in rows if r["period"] == per]
        out[per] = {}
        if not sub:
            out[per] = "未使用日の保存ログなし（優位性は未判定）" if per == "final" else "対象なし"
            continue
        groups = {"通常モデル全体": sub, "一般開催": [r for r in sub if r["grade"] == "一般"]}
        for v in sorted({r["version"] for r in sub}):
            groups["版" + v] = [r for r in sub if r["version"] == v]
        out[per] = {g: summarize(s) for g, s in groups.items() if s}
    (args.out / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    import csv
    with open(args.out / "races.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(out["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
