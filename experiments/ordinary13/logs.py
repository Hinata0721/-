"""Replay the last site decision and check the as-of time independently."""
import gzip
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np
from proof import receipt
from common import BASE, COMBOS, ROOT, TIERS, combo_ok, key

JST = timezone(timedelta(hours=9))
OPS_REVS = ("cbc94af3567df632ca2fd3148e868bc6875a40eb",
            "1fd6ab6afd64edab69d2142fce2c2c82ee481e2c", BASE)


def read_runs():
    by_url = {}
    for ref in OPS_REVS:
        # All three blobs are in the fixed input's own history.
        blob = subprocess.check_output(["git", "-C", str(ROOT), "show", ref + ":ops/status.json"])
        for r in json.loads(blob)["runs"]:
            if r.get("started") and r.get("url"):
                start = datetime.fromisoformat(r["started"]).replace(tzinfo=JST)
                end_min = datetime.fromisoformat(r["at"]).replace(tzinfo=JST)
                by_url[r["url"]] = start, end_min + timedelta(minutes=1), r["result"]
    by_day = defaultdict(list)
    for start, end, status in by_url.values():
        by_day[start.date().isoformat()].append((start, end, status))
    return by_day


def finish_bound(r, runs):
    at = datetime.fromisoformat(r["at"]).astimezone(JST)
    if at.date().isoformat() != r["day"]:
        return None
    found = [(end, status) for start, end, status in runs[r["day"]] if start <= at < end]
    if len(found) == 1 and found[0][1] == "success":
        return found[0][0]  # exclusive upper bound, in JST


def deadline(k, cards):
    if k in cards:
        return datetime.fromisoformat(k[0] + "T" + cards[k][0]).replace(tzinfo=JST)


def records(name):
    files = sorted((ROOT / "snapshots" / name).glob("*.jsonl")) + [ROOT / "work" / (name + ".jsonl")]
    for path in files:
        with path.open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def full_odds(row):
    o = row.get("odds3t") or {}
    if set(o) == set(COMBOS):
        x = np.array([o[c] for c in COMBOS], dtype=float)
        if np.isfinite(x).all() and (x > 0).all():
            return x


def replay(cards, years):
    runs = read_runs()
    odds = defaultdict(list)
    for row in records("odds_history"):
        k = key(row)
        tm = row.get("at")
        if tm and k in cards and tm.zfill(5) < cards[k][0]:
            x = full_odds(row)
            if x is not None:
                odds[k, tm].append(x)
    years["2026"]["odds120_pre"] = len({k for k, tm in odds})

    history = defaultdict(list)
    run_by_min = defaultdict(set)
    for r in records("live_log"):
        k = key(r)
        history[k].append(r)
        run_by_min[k, r["at"][11:16]].add(r["at"])
    years["2026"]["live_any"] = len(history)
    seen_snap, verified_snap = set(), set()
    for path in sorted((ROOT / "snapshots/2026/12").glob("*.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                k = key(r)
                seen_snap.add(k)
                bi = r.get("beforeinfo") or {}
                boats = bi.get("boats") or {}
                ats = run_by_min[k, r.get("at")]
                if (k not in cards or len(ats) != 1 or len(boats) != 6 or
                    any(b.get("ex_time") is None for b in boats.values()) or
                    (bi.get("weather") or {}).get("wind") is None):
                    continue
                end = finish_bound({"day": k[0], "at": next(iter(ats))}, runs)
                if end and end <= deadline(k, cards):
                    verified_snap.add(k)
    years["2026"].update(snapshot_any=len(seen_snap), snapshot_ex_wind_pre=len(verified_snap))
    details = {}
    for path in (ROOT / "work/pred_detail").glob("*.json"):
        for tag, r in json.loads(path.read_text()).items():
            details[path.stem, *map(int, tag.split("-"))] = r
    rec = {key(r): r for r in json.loads((ROOT / "work/live_record.json").read_text())["races"]}

    def preclose(k, r):
        end = finish_bound(r, runs)
        dl = deadline(k, cards)
        return end if (dl and end and end <= dl and r.get("deadline") == cards[k][0]) else None

    def market_for(k, r, end):
        sh = r.get("shadow") or {}
        tm = sh.get("odds_at")
        if not end or not tm or tm.zfill(5) >= min(cards[k][0], end.strftime("%H:%M")):
            return None
        matches = odds.get((k, tm), [])
        if not matches or not all(np.array_equal(matches[0], a) for a in matches):
            return None
        prices = dict(zip(COMBOS, matches[0]))
        if not sh.get("odds18") or any(prices.get(c) != p for c, p in
                zip(sh["combos18"], sh["odds18"], strict=True)):
            return None
        market = 1 / matches[0]
        return market / market.sum()

    def check(r, ds):
        a = r["combos"]
        if r["version"] != "2.1" or len(set(a)) != 13 or not all(map(combo_ok, a)):
            raise ValueError(f"Unexpected site format {key(r)}")
        tickets = ds.get("tickets", [])
        detail_match = (ds.get("at") == r["at"] and ds.get("state") == r["state"] and
                        [t["combo"] for t in tickets] == a and [t["tier"] for t in tickets] == TIERS)
        sh = r.get("shadow") or {}
        top = sh.get("combos18", [])
        p = np.array(sh.get("probs18") or [])
        if len(top) == len(set(top)) == len(p) == 18 and all(map(combo_ok, top)):
            exact = [top[i] for i in np.argsort(-p, kind="stable")[:13]] == a
        else:
            exact = False
        return exact, detail_match

    audit, training, eligible = [], [], []
    for k, rows in sorted(history.items()):
        final = rows[-1]  # same append/rotation contract as reconcile.py
        if k not in cards:
            raise ValueError(f"Missing card for saved decision {k}")
        end = preclose(k, final)
        market = market_for(k, final, end)
        if k[0] <= "2026-12-04" and final.get("grade") == "一般" and market is not None:
            training.append((k, cards[k][1], market))
        if len(final["combos"]) != 13:
            continue
        exact, detail_match = check(final, details.get(k, {}))
        saved = rec.get(k, {})
        history_match = all(saved.get(f) == final.get(f) for f in ["at", "state", "combos"])
        row = dict(day=k[0], jcd=k[1], rno=k[2], final_at=final["at"], deadline=final.get("deadline"),
                   final_state=final["state"], top18_matches=exact, details_match=detail_match,
                   history_matches=history_match, final_pre=bool(end), final_combos=" ".join(final["combos"]),
                   replay_at="", evidence_ref="", before="", grade="", model="", state="",
                   odds_verified=False, combos="")
        audit.append(row)
        r, ref = final, BASE
        if end is None:
            # The site history may have been overwritten by a job finishing too late.
            # Select the latest proven refresh using only clocks and saved site payloads.
            candidates = sorted((x for x in rows[:-1] if len(x["combos"]) == 13),
                                key=lambda x: x["at"], reverse=True)
            for earlier in candidates:
                end = preclose(k, earlier)
                if end:
                    ds, ref = receipt(earlier, deadline(k, cards))
                    exact, detail_match = check(earlier, ds)
                    if ref and exact and detail_match:
                        r = earlier
                        market = market_for(k, r, end)
                        break
            else:
                continue
        if end and detail_match and history_match and exact and len(cards[k][1]) == 6:
            row.update(replay_at=r["at"], evidence_ref=ref, before=end.isoformat(),
                       grade=r.get("grade"), model=r.get("model"), state=r["state"],
                       odds_verified=market is not None, combos=" ".join(r["combos"]))
            eligible.append((k, r, cards[k][1], market))
    return audit, training, eligible
