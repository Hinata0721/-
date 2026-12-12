"""Compare only identical race keys. Site receipts and log-only proxies stay separate."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import subprocess

from archive import ROOT, card, race_id
from parse import parse_b, parse_k
from model import bands, features, predict, TEXT

PROXY = [f"2026-12-{i:02}" for i in range(4, 9)]
RELEASE_DAY = "2026-12-10"
COMBOS = set(TEXT)


def day_picks(model, day, root=ROOT):
    if int(day.replace("-", "")) <= model["train_end"]:
        raise ValueError("Inference day overlaps training")
    _, cards = card(day, root)
    keys = list(cards)
    if not keys:
        raise ValueError("No usable cards")
    x = features([cards[k][0] for k in keys], *zip(*keys))
    return dict(zip(keys, bands(predict(model, x))))


def cutoff(r):
    return datetime.fromisoformat(f"{r['day']}T{r['deadline']}:00+09:00") - timedelta(minutes=5)


def latest(log):
    out = {}
    for r in log:
        k = race_id(r)
        if not r.get("deadline") or datetime.fromisoformat(r["at"]) > cutoff(r):
            continue
        if k not in out or r["at"] > out[k]["at"]:
            out[k] = r
        elif r["at"] == out[k]["at"] and r != out[k]:
            raise ValueError(f"Contradictory log entries {k}")
    return out


def valid(r, version):
    wind = (r.get("wx") or {}).get("wind")
    t = r.get("combos") or []
    return (r["model"] == "main" and r.get("engine") == "mix" and str(r.get("version")) == version
            and (version != "2.2" or r.get("engine13") == "mix13")
            and r.get("grade") == "一般" and r["state"] in ("bet", "skip")
            and type(wind) in (int, float) and 0 <= wind <= 4 and len(t) == 13
            and len(set(t)) == 13 and set(t) <= COMBOS)


def released(log, manifest, read):
    """Named recommendations are fixed; only corroborated final log skips are controls."""
    lookup = {(race_id(r), r["at"]): r for r in log}
    if len(lookup) != len(log):
        raise ValueError("Non-unique site/log keys")
    last = latest(log)
    daily, cache = {}, {}
    if not manifest or len({race_id(r) for r in manifest}) != len(manifest):
        raise ValueError("Empty or duplicate release manifest")
    for m in manifest:
        if m["day"] != RELEASE_DAY or not re.fullmatch(r"[0-9a-f]{8,40}", m["ref"]):
            raise ValueError("Unexpected release reference")
        if m["ref"] not in cache:
            cache[m["ref"]] = read(m["ref"])
        detail = cache[m["ref"]]
        published = datetime.fromisoformat(m["verified_at"].replace("Z", "+00:00"))
        wanted = race_id(m)
        if f"{wanted[0]}-{wanted[1]}" not in detail:
            raise ValueError("Manifest key missing from release")
        for name, line in detail.items():
            k = tuple(map(int, name.split("-")))
            r = lookup.get((k, line["at"]))
            if not r or r["day"] != RELEASE_DAY:
                if k == wanted:
                    raise ValueError("Missing log entry")
                continue
            if k != wanted and (r["state"] != "skip" or r != last.get(k)):
                continue
            if not datetime.fromisoformat(r["at"]) <= published <= cutoff(r):
                if k == wanted:
                    raise ValueError("Late or inverted release")
                continue
            if not valid(r, "2.2"):
                if k == wanted and r.get("grade") == "一般":
                    raise ValueError("Expected ordinary recommendation missing")
                continue
            if k == wanted and r["state"] != "bet":
                raise ValueError("Release is not a recommendation")
            if (any(r[key] != line[key] for key in ("grade", "model", "state", "deadline"))
                    or r["combos"] != [t["combo"] for t in line["tickets"]]):
                raise ValueError("Site and log disagree")
            if k in daily and r != daily[k]:
                raise ValueError("Conflicting releases")
            daily[k] = r
    return daily


def freeze(model, day, receipts=None, root=ROOT, evidence=None):
    picks = day_picks(model, day, root)
    p = root / "snapshots/live_log" / (day + ".jsonl")
    log = [json.loads(s) for s in p.read_text(encoding="utf8").splitlines() if s.strip()]
    if any(r["day"] != day for r in log):
        raise ValueError("Wrong log day")
    if receipts is not None:
        def read(ref):
            if evidence:
                return json.loads((evidence / f"{ref}.json").read_text(encoding="utf8"))
            return json.loads(subprocess.check_output(
                ["git", "-C", str(root), "show", f"{ref}:work/pred_detail/{day}.json"]))
        ordinary = released(log, receipts, read)
    else:
        ordinary = {k: r for k, r in latest(log).items() if valid(r, "2.1")}
    rows = []
    for k, r in sorted(ordinary.items()):
        if k not in picks:
            raise ValueError(f"Missing features for {day} {k}")
        rows.append({"key": (day, *k), "state": r["state"], "base": r["combos"],
                     "new": sum(picks[k].values(), [])})
    return rows


def settle(day, root=ROOT):
    p = root / "raw" / "K" / ("k" + day.replace("-", "")[2:] + ".lzh")
    races, entries = parse_k(str(p))
    _, program = parse_b(str(root / "raw" / "B" / ("b" + day.replace("-", "")[2:] + ".lzh")))
    def roster(boats):
        groups = defaultdict(list)
        for row in boats:
            groups[race_id(row)].append((row["lane"], row["toban"]))
        return {k: sorted(v) for k, v in groups.items() if len(v) == 6}
    before, after = roster(program), roster(entries)
    final = {}
    for r in races:
        k = (day, *race_id(r))
        if k in final or day != r["date"]:
            raise ValueError("Duplicate or wrong settlement")
        if race_id(r) not in before or before[race_id(r)] != after.get(race_id(r)):
            continue
        if r["tri"] in COMBOS and (r["tri_pay"] or 0) > 0:
            final[k] = (r["tri"], r["tri_pay"])
    return final


def reason(row, tag):
    t, y = row[tag], row["result"]
    if y in t:
        return "exact"
    if not any(a[0] == y[0] for a in t):
        return "winner"
    return "third" if any(a[:3] == y[:3] for a in t) else "second"


def stats(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    out = {"n": n, "cost_each": 1300 * n,
           "changed": sum(set(r["base"]) != set(r["new"]) for r in rows),
           "gained": sum(r["result"] in r["new"] and r["result"] not in r["base"] for r in rows),
           "lost": sum(r["result"] not in r["new"] and r["result"] in r["base"] for r in rows)}
    for tag in ["base", "new"]:
        counts = Counter(reason(r, tag) for r in rows)
        payout = sum(r["pay"] for r in rows if r["result"] in r[tag])
        out[tag] = {"outcomes": dict(counts), "hit_pct": round(100 * counts["exact"] / n, 3),
                    "yen": payout, "return_pct": round(100 * payout / (1300 * n), 3)}
    return out


def paired(rows):
    mx = max((r for r in rows if r["result"] in r["base"] or r["result"] in r["new"]),
             key=lambda r: (r["pay"], r["key"]), default=None)
    return {"all": stats(rows), "removed": [mx["key"], mx["pay"]] if mx else None,
            "without_largest": stats([r for r in rows if r is not mx])}


def evaluate(rows, final):
    if len({tuple(r["key"]) for r in rows}) != len(rows):
        raise ValueError("Repeated forecast")
    scored = []
    for row in rows:
        for tag in ("base", "new"):
            t = row[tag]
            if len(t) != 13 or len(set(t)) != 13 or not set(t) <= COMBOS:
                raise ValueError("Expected 13 distinct exact outcomes")
        k = tuple(row["key"])
        if k in final:
            y, p = final[k]
            scored.append(dict(row, result=y, pay=p))
    out = {"forecasts": len(rows), "unsettled": len(rows) - len(scored)}
    for s in ["bet", "skip"]:
        cohort = [r for r in scored if r["state"] == s]
        out[s] = paired(cohort)
        out[s]["daily"] = {d: stats([r for r in cohort if r["key"][0] == d])
                           for d in sorted({r["key"][0] for r in rows})}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=Path(__file__).with_name("weights.json"))
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("predict")
    a.add_argument("day")
    a = sub.add_parser("freeze")
    a.add_argument("manifest", type=Path)
    a.add_argument("--evidence", type=Path, help="local exports named <ref>.json instead of git show")
    a = sub.add_parser("score")
    a.add_argument("frozen", type=Path)
    args = p.parse_args()
    if args.mode == "score":
        frozen = json.loads(args.frozen.read_text(encoding="utf8"))
        final = {k: v for d in PROXY + [RELEASE_DAY] for k, v in settle(d).items()}
        result = {tag: evaluate(rows, final) for tag, rows in frozen.items()}
    else:
        model = json.loads(args.weights.read_text(encoding="utf8"))
        if args.mode == "predict":
            result = {f"{j}-{r}": items for (j, r), items in day_picks(model, args.day).items()}
        else:
            manifest = json.loads(args.manifest.read_text(encoding="utf8"))["rows"]
            result = {"v21_log_only": [r for day in PROXY for r in freeze(model, day)],
                      "v22_site": freeze(model, RELEASE_DAY, manifest, evidence=args.evidence)}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
