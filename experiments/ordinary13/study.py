"""Two separate entry points: freeze on development dates, then score held-out days."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from archives import inventory, six_finishers
from common import BASE, ROOT, TIERS
from logs import replay
from models import conditional, fit, ranked

GRID = (0.25, 0.50, 0.75)
METHODS = ("conditional", "market")
TUNE_START, TEST_START, TEST_END = "2026-12-05", "2026-12-07", "2026-12-08"
MISS = ("head_absent", "second_absent", "third_absent", "hit")


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def table(path, rows):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    raw = buf.getvalue().encode()
    path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def diagnose(picks, tri):
    for length in (3, 2, 1):
        if any(c[:2*length-1] == tri[:2*length-1] for c in picks):
            return MISS[length]
    return MISS[0]


def get_data(stage):
    # New research files are outside these paths. Refuse silently changed input files.
    paths = ["raw/B", "raw/K", "data", "snapshots", "work/live_log.jsonl",
             "work/live_record.json", "work/pred_detail", "work/day_results", "work/odds_history.jsonl"]
    subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", BASE, "--", *paths], check=True)
    years, cards, results = inventory()
    audit, train, eligible = replay(cards, years)
    if stage == "tune":
        # Inventory uses settlement presence; only development labels reach selection.
        results = {k: v for k, v in results.items() if k[0] < TEST_START}
    for a in audit:
        y = years[a["day"][:4]]
        k = (a["day"], a["jcd"], a["rno"])
        a["settled"] = k in results
        y["final13"] += 1
        y["proven13"] += bool(a["replay_at"])
        y["ordinary_settled13"] += bool(a["replay_at"] and a["grade"] == "一般" and a["settled"])
    return years, results, audit, train, eligible


def compare(tickets, challenger, k, row, result):
    tri, payout = result
    if len(challenger) != 13 or len(set(challenger)) != 13:
        raise ValueError(f"Invalid challenger {k}")
    return dict(day=k[0], jcd=k[1], rno=k[2], grade=row.get("grade"), model=row["model"],
                state=row["state"], at=row["at"], tri=tri, tri_pay=payout,
                site=" ".join(tickets), challenger=" ".join(challenger),
                site_rank=tickets.index(tri)+1 if tri in tickets else 0,
                challenger_rank=challenger.index(tri)+1 if tri in challenger else 0,
                site_error=diagnose(tickets, tri), challenger_error=diagnose(challenger, tri))


def metrics(rows, method):
    winners = [r for r in rows if r[method + "_rank"]]
    n, hit = len(rows), len(winners)
    ret = sum(r["tri_pay"] for r in winners)
    return dict(n=n, hit=hit, stake=n*1300, returned=ret, hit_pct=round(100*hit/n, 3) if n else None,
                roi_pct=round(100*ret/(1300*n), 3) if n else None,
                errors=dict(Counter(r[method + "_error"] for r in rows)),
                tiers=dict(Counter(TIERS[r[method + "_rank"]-1] for r in winners)))


def max_paid(rows, methods):
    won = [r for r in rows if any(r[m + "_rank"] for m in methods)]
    if won:
        return min(won, key=lambda r: (-r["tri_pay"], r["day"], r["jcd"], r["rno"]))


def paired(rows):
    methods = ("site", "challenger")
    top = max_paid(rows, methods)
    trimmed = [r for r in rows if r is not top]
    discord = Counter((bool(r["site_rank"]), bool(r["challenger_rank"])) for r in rows)
    lost, gained = discord[True, False], discord[False, True]
    result = dict(site=metrics(rows, "site"), challenger=metrics(rows, "challenger"),
                  both=discord[True, True], site_only=lost, challenger_only=gained,
                  neither=discord[False, False], mcnemar_p=round(binomtest(gained, gained+lost).pvalue, 5)
                  if lost+gained else 1.0)
    def identity(r):
        return [r["day"], r["jcd"], r["rno"], r["tri_pay"]] if r else None
    result["common_max"] = dict(removed=identity(top), **{m: metrics(trimmed, m) for m in methods})
    result["own_max"] = {}
    for m in methods:
        own = max_paid(rows, [m])
        result["own_max"][m] = dict(removed=identity(own),
                                    **metrics([r for r in rows if r is not own], m))
    return result


def tune(out, data):
    _, labels, _, train, eligible = data
    weights = fit(train)
    validation = [(k,r,c,m) for k,r,c,m in eligible if TUNE_START <= k[0] < TEST_START
                  and r.get("grade") == "一般" and k in labels]
    alternatives = {(method, weight): [] for method in METHODS for weight in GRID}
    for k, r, card, market in validation:
        signals = {"conditional": conditional(card, weights), "market": market}
        for (method, w), rows in alternatives.items():
            picks = ranked(r, signals[method], w)
            rows.append(compare(r["combos"], picks, k, r, labels[k]))
    # Primary objective exact hits; tie: smaller correction, then fixed METHODS order.
    winner = max(alternatives, key=lambda pair: (
        sum(bool(r["challenger_rank"]) for r in alternatives[pair]), -pair[1], -METHODS.index(pair[0])))
    locked = dict(base=BASE, train_by_day=dict(sorted(Counter(k[0] for k,_,_ in train).items())),
                  tune_dates=[TUNE_START, "2026-12-06"], test_dates=[TEST_START, TEST_END],
                  validation_site=metrics(alternatives[winner], "site"),
                  grid=[dict(method=m, weight=w, **metrics(rows, "challenger"))
                        for (m,w), rows in alternatives.items()],
                  method=winner[0], weight=winner[1], conditional_parameters=[w.tolist() for w in weights])
    dump(out / "locked.json", locked)


def test(out, data, lockfile):
    years, labels, audit, _, eligible = data
    lock = json.loads(lockfile.read_text())
    if lock["base"] != BASE or lock["test_dates"] != [TEST_START, TEST_END]:
        raise ValueError("Input/holdout mismatch")
    weights = [np.array(w) for w in lock["conditional_parameters"]]
    audit_map = {(a["day"], a["jcd"], a["rno"]): a for a in audit}
    scored = []
    for k, r, card, market in eligible:
        if not TEST_START <= k[0] <= TEST_END or k not in labels:
            continue
        signal = market if lock["method"] == "market" else conditional(card, weights)
        picks = ranked(r, signal, lock["weight"])
        row = compare(r["combos"], picks, k, r, labels[k])
        row.update(final_pre=audit_map[k]["final_pre"], odds_verified=market is not None)
        scored.append(row)
    stats = {}
    ordinary = [r for r in scored if r["grade"] == "一般"]
    # Separate return-only sensitivity on races whose archived K lists six finishers.
    clean = set().union(*(six_finishers(day) for day in sorted({r["day"] for r in ordinary})))
    for name, sub in [("ordinary_six_finish_in_K", [r for r in ordinary
                           if (r["day"], r["jcd"], r["rno"]) in clean]), ("ordinary", ordinary), ("all_main_display", scored),
                      ("ordinary_final_pre", [r for r in ordinary if r["final_pre"]])]:
        stats[name] = {s: paired([r for r in sub if s == "all" or r["state"] == s])
                       for s in ("all","bet","skip")}
    daily = []
    for day in sorted({r["day"] for r in ordinary}):
        for state in ("all","bet","skip"):
            sub = [r for r in ordinary if r["day"] == day and (state == "all" or r["state"] == state)]
            for m in ("site","challenger"):
                v = metrics(sub,m)
                daily.append(dict(day=day, state=state, method=m,
                                  **{f:v[f] for f in ("n","hit","hit_pct","roi_pct","stake","returned")}))
    summary = dict(input=BASE, lock_sha256=hashlib.sha256(lockfile.read_bytes()).hexdigest(),
                   annual=years, replay={f: sum(bool(a[f]) for a in audit) for f in
                                          ("top18_matches","details_match","history_matches","final_pre","replay_at","settled")},
                   test=stats, daily=daily)
    table(out / "site-replay.csv.gz", audit)
    table(out / "holdout.csv", scored)
    dump(out / "results.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["tune","test"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lock", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "test" and not args.lock:
        p.error("test requires --lock")
    data = get_data(args.stage)
    if args.stage == "tune":
        tune(args.out, data)
    else:
        test(args.out, data, args.lock)
