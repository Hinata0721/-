"""Chronological card-only backtests. No site comparison in this file."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from model import calibrate, features, fit, labels, predict, top13

# validation start, evaluation start, evaluation exclusive end
FOLDS = [(20240701, 20250101, 20250701), (20250101, 20250701, 20260101),
         (20250701, 20260101, 20261201)]


def span(a, b):
    parse = lambda n: datetime.strptime(str(n), "%Y%m%d")
    return (parse(b) - parse(a)).days


def batch(x):
    return features(x["card"], x["venue"], x["race"])


def stats(probs, tri, pay, days):
    n = len(tri)
    if not n:
        return {"races": 0}
    s, o = labels(tri)
    hit = (top13(probs) == (s * 6 + o)[:, None]).any(axis=1)
    return {"races": n, "per_day": round(n / days, 3), "hits": int(hit.sum()),
            "hit_pct": round(100 * hit.mean(), 3), "return_yen": int(pay[hit].sum()),
            "return_pct": round(100 * pay[hit].sum() / (n * 1300), 3),
            "nll": float(-np.log(probs[np.arange(n), s * 6 + o]).mean())}


def confidence(p):
    return np.take_along_axis(p, top13(p), axis=1).sum(axis=1)


def reference_pool(data):
    eligible = data["ordinary"] & (data["wind"] >= 0) & (data["wind"] <= 4)
    # Known SG/PG1/G1/G2 dates from the repository's #19 calendar.
    path = Path(__file__).with_name("major_dates.json")
    for a, b, venue in json.loads(path.read_text()):
        lo = np.searchsorted(data["day"], int(a.replace("-", "")))
        hi = np.searchsorted(data["day"], int(b.replace("-", "")), side="right")
        eligible[lo:hi] &= data["venue"][lo:hi] != venue
    return eligible


def run(data):
    d = data["day"]
    if d.min() != 20220101 or d.max() != 20261130 or (np.diff(d) < 0).any():
        raise ValueError("Expected 2022-01 through 2026-11 sorted by day")
    eligible = reference_pool(data)
    x = batch(data)
    reports = []
    for val, test, stop in FOLDS:
        n = int(np.searchsorted(d, val))
        valid = (d >= val) & (d < test) & eligible
        check = (d >= test) & (d < stop) & eligible
        m = fit(x[:n], data["tri"][:n])
        m["scale"] = calibrate(m, x[valid], data["tri"][valid])
        scores = confidence(predict(m, x[valid]))
        k = 18 * span(val, test)
        threshold = float(np.sort(scores)[-k])
        probs = predict(m, x[check])
        selected = confidence(probs) >= threshold
        r = {"train": [int(d.min()), int(d[n - 1]), n], "iterations": m["iterations"],
             "valid_start": val, "valid_n": int(valid.sum()), "valid_selected": int((scores >= threshold).sum()),
             "scale": m["scale"], "threshold": threshold, "test": [test, stop], "days": span(test, stop),
             "eligible": int(check.sum())}
        for name, mask in [("selected", selected), ("skipped", ~selected)]:
            r[name] = stats(probs[mask], data["tri"][check][mask], data["pay"][check][mask], r["days"])
        reports.append(r)
        print(json.dumps(r), flush=True)
    # All known, pre-December labels; no December calibration or selection.
    result = fit(x, data["tri"])
    result.update(scale=reports[-1]["scale"], train_start=int(d.min()), train_end=int(d.max()), n=len(d))
    return reports, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with np.load(args.archive, allow_pickle=False) as f:
        reports, model = run(dict(f))
    args.output.mkdir(exist_ok=True, parents=True)
    for name, value in [("historical", reports), ("weights", model)]:
        (args.output / (name + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
