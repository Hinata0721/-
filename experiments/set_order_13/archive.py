"""Build an offline, date-sorted matrix from the existing program and results."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import date, timedelta
import gzip
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "scripts"))
from parse import parse_b  # repository's offline CP932 parser

START = date(2022, 1, 1)
END = date(2026, 11, 30)
CLASS = {"A1": 3, "A2": 2, "B1": 1, "B2": 0}
GRADED = re.compile(r"SG|P?G(?:I{1,3}|[123])|グランプリ|グランドチャンピオン|ダービー|オールスター")


def race_id(row):
    return int(row["jcd"]), int(row["rno"])


def card(day, root=ROOT):
    """No settlement fields, actual courses or post-race weather in this path."""
    day = date.fromisoformat(day)
    path = root / "raw" / "B" / f"b{day:%y%m%d}.lzh"
    races, boats = parse_b(str(path))
    groups = defaultdict(list)
    for b in boats:
        groups[race_id(b)].append(b)
    count = Counter(map(race_id, races))
    out = {}
    for r in races:
        k = race_id(r)
        bs = sorted(groups[k], key=lambda x: x["lane"])
        if (count[k] != 1 or [b["lane"] for b in bs] != list(range(1, 7))
                or len({b["toban"] for b in bs}) != 6):
            continue
        x = [[b["nat_win"], b["nat_2"], b["loc_win"], b["loc_2"],
              b["motor_2"], b["boat_2"], b["age"], b["weight"], CLASS[b["cls"]]]
             for b in bs]
        title = "".join(r["title"].upper().split())
        ordinary_proxy = bool(title) and not GRADED.search(title)
        out[k] = (x, ordinary_proxy)
    return len(races), out


def historical_day(args):
    root, day, labels = args
    n, cards = card(day, root)
    rows = []
    for (j, r), (x, ordinary) in cards.items():
        if (j, r) not in labels:
            continue
        tri, pay, wind = labels[j, r]
        rows.append((int(day.replace("-", "")), j, r, x, ordinary, int(tri.replace("-", "")), pay, wind))
    return day[:4], (n, len(cards), len(labels), len(rows)), rows


def build(path, root=ROOT, workers=3):
    labels = defaultdict(dict)
    with gzip.open(root / "data/results_all_races.csv.gz", "rt", encoding="utf8") as f:
        for row in csv.DictReader(f):
            day, k = row["date"], race_id(row)
            if day < START.isoformat() or day > END.isoformat():
                continue
            if k in labels[day]:
                raise ValueError(f"Duplicate settlement: {day} {k}")
            t = row["tri"]
            if re.fullmatch(r"[1-6]-[1-6]-[1-6]", t) and len(set(t)) == 4 and float(row["tri_pay"] or 0) > 0:
                labels[day][k] = (t, int(float(row["tri_pay"])), float(row["wind"] or "nan"))
    days = [(START + timedelta(days=i)).isoformat() for i in range((END - START).days + 1)]
    if set(labels) != set(days):
        raise ValueError("Missing result dates; check archive version")
    counts = defaultdict(lambda: np.zeros(4, dtype=int))
    batches = []
    tasks = ((root, d, labels[d]) for d in days)
    with ProcessPoolExecutor(workers) as pool:
        for year, n, rows in pool.map(historical_day, tasks, chunksize=5):
            counts[year] += n
            if rows:
                batches.append([np.asarray(col, dtype=dtype) for col, dtype in zip(zip(*rows),
                                ("i4", "i2", "i2", "f4", "?", "i2", "i4", "f4"))])
    arrays = dict(zip("day venue race card ordinary tri pay wind".split(), map(np.concatenate, zip(*batches))))
    print("year scheduled complete_B settled_K joined")
    for year, n in sorted(counts.items()):
        print(year, *n)
    np.savez(path, **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    build(args.output, workers=args.workers)
