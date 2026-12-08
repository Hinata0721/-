"""前回の補正案だけが当てたレースと、現行だけが当てたレースを並べる（一般開催・12月7〜8日）。

ORDINARY13_ROOT=<2616c095の作業ツリー> python experiments/swap1/diff19.py --out <出力先>
M=現行モデルの順位（保存は上位18点まで。19+はそれより下）、O=締切前オッズの順位（120通り中）。
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from study import HERE, load_replay

BASE = "2616c095c4a469276a53c5cac6503a13b8b87e97"
VENUE = "桐生 戸田 江戸川 平和島 多摩川 浜名湖 蒲郡 常滑 津 三国 びわこ 住之江 尼崎 鳴門 丸亀 児島 宮島 徳山 下関 若松 芦屋 福岡 唐津 大村".split()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    replay = load_replay(BASE)
    from archives import inventory
    from common import COMBOS
    years, cards, _ = inventory()
    _, _, eligible = replay(cards, years)
    found = {k: (r, m) for k, r, _c, m in eligible}
    rows = []
    for h in csv.DictReader(open(HERE.parent / "ordinary13" / "holdout.csv")):
        site_hit, ch_hit = int(h["site_rank"]) > 0, int(h["challenger_rank"]) > 0
        if h["grade"] != "一般" or site_hit == ch_hit:
            continue
        k = (h["day"], int(h["jcd"]), int(h["rno"]))
        r, m = found[k]
        sh = r["shadow"]
        top = [sh["combos18"][i] for i in np.argsort(-np.array(sh["probs18"]), kind="stable")]
        orank = {COMBOS[i]: j + 1 for j, i in enumerate(np.argsort(-m, kind="stable"))}
        tag = lambda c: f"{c}(M{top.index(c) + 1 if c in top else '19+'}/O{orank[c]})"
        site, ch = h["site"].split(), h["challenger"].split()
        rows.append(dict(
            side="補正だけ的中" if ch_hit else "現行だけ的中", day=h["day"], race=f"{VENUE[k[1] - 1]}{k[2]}R",
            state="おすすめ" if h["state"] == "bet" else "見送り", tri=h["tri"], pay=h["tri_pay"],
            hit_model_rank=top.index(h["tri"]) + 1 if h["tri"] in top else "19+", hit_odds_rank=orank[h["tri"]],
            miss_of_other=h["site_error"] if ch_hit else h["challenger_error"],
            swapped=sum(c not in site for c in ch),
            inserted=" ".join(tag(c) for c in ch if c not in site),
            removed=" ".join(tag(c) for c in site if c not in ch)))
    rows.sort(key=lambda r: (r["side"], r["state"], r["day"], r["race"]))
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "diff19.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows))


if __name__ == "__main__":
    main()
