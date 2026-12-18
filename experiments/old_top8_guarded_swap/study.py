"""Offline experiment. The manifest must be frozen before opening settlements."""
import argparse
from collections import Counter
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import re
import subprocess

COMBO = re.compile(r"([1-6])-([1-6])-([1-6])\Z")

def is_combo(s):
    m = COMBO.fullmatch(s) if isinstance(s, str) else None
    return bool(m and len(set(m.groups())) == 3)

def valid(tickets):
    return isinstance(tickets, list) and len(tickets) == 13 and all(map(is_combo, tickets)) and len(set(tickets)) == 13

def propose(base, old):
    """One swap. Old model top 8 may add a third; protect current top 8 and (1, 2) coverage."""
    if not valid(base) or not valid(old):
        return base
    coverage = Counter(s[:3] for s in base)
    for candidate in old[:8]:
        if candidate in base or not coverage[candidate[:3]]:
            continue
        for i in range(12, 7, -1):
            current = base[i]
            if current in old:
                continue
            if coverage[current[:3]] > 1 or current[:3] == candidate[:3]:
                return base[:i] + [candidate] + base[i+1:]
    return base

def read(repo, ref, relative):
    if not re.fullmatch(r"[0-9a-f]{8,40}", ref):
        raise ValueError("expected immutable commit identifier")
    return subprocess.check_output(["git", "-C", repo, "show", f"{ref}:{relative}"], text=True, encoding="utf-8")

def race_key(r):
    return r["day"], int(r["jcd"]), int(r["rno"])

def disclosed(source, manifests):
    indexed = {}
    for row in source:
        indexed.setdefault((*race_key(row), row["at"]), []).append(row)
    seen = set()
    for m, detail in manifests:
        k = race_key(m)
        if k in seen:
            raise ValueError(f"duplicate manifest race {k}")
        seen.add(k)
        rr = indexed.get((*k, detail["at"]), [])
        if len(rr) != 1:
            raise ValueError(f"not a unique archived row: {k}")
        row = rr[0]
        deadline = datetime.fromisoformat(k[0] + "T" + detail["deadline"] + ":00+09:00")
        released = datetime.fromisoformat(m["verified_at"].replace("Z", "+00:00"))
        issue = datetime.fromisoformat(row["at"])
        if not issue <= released <= deadline - timedelta(minutes=5):
            raise ValueError(f"invalid cutoff for {k}")
        if row["state"] != detail["state"] or row["grade"] != detail["grade"]:
            raise ValueError(f"site/log selection mismatch: {k}")
        if (row.get("model"), str(row.get("version")), row.get("engine"), row.get("engine13")) != ("main", "2.2", "mix", "mix13"):
            continue
        t = row["combos"]
        if not valid(t) or t != [x["combo"] for x in detail["tickets"]]:
            raise ValueError(f"ordinary 13 parity failed: {k}")
        if row["grade"] != "一般":
            continue
        wind = row.get("wx", {}).get("wind")
        if type(wind) not in (int,float) or not 0 <= wind <= 4:
            continue
        old = (row.get("prod") or {}).get("combos")
        yield {"key":k, "state":row["state"], "base":t, "candidate":propose(t,old),
               "old_available":valid(old)}

def hit_type(tickets, result):
    if result in tickets:
        return "hit"
    if not any(t[0] == result[0] for t in tickets):
        return "winner_missing"
    if not any(t[:3] == result[:3] for t in tickets):
        return "first_two_missing"
    return "third_missing"

def stats(rows):
    n = len(rows)
    if not n:
        return {"races":0}
    gained = sum(r["candidate_hit"] and not r["base_hit"] for r in rows)
    lost = sum(r["base_hit"] and not r["candidate_hit"] for r in rows)
    x = {"races":n,"swaps":sum(r["base"]!=r["candidate"] for r in rows),"gained":gained,"lost":lost,
         "stake_yen_each": n*1300}
    for tag in ("base","candidate"):
        hits=sum(r[tag+"_hit"] for r in rows)
        pay=sum(r["payout"] for r in rows if r[tag+"_hit"])
        x[tag]={"hits":hits,"hit_rate":hits/n,"payout_yen":pay,"roi":pay/(1300*n),
                "diagnosis":dict(Counter(hit_type(r[tag],r["result"]) for r in rows))}
    return x

def evaluate(forecasts, settlements):
    from collections import defaultdict
    results = defaultdict(set)
    for r in settlements:
        k = race_key(r)
        p = r.get("tri_pay")
        if is_combo(r.get("result")) and type(p) is int and p > 0:
            results[k].add((r["result"],p))
        else:
            results[k].add((None, None))
    counts = Counter()
    pairs = []
    for r in forecasts:
        k = tuple(r["key"])
        vals = results[k]
        counts["eligible"] += 1
        if not r["old_available"]:
            counts["without_old"] += 1
        if len(vals)!=1 or (None,None) in vals:
            counts["invalid_or_missing_settlement"] += 1
            continue
        result,payout = next(iter(vals))
        pairs.append(dict(r,result=result,payout=payout,base_hit=result in r["base"],candidate_hit=result in r["candidate"]))
    def paired(rows):
        mx = max((r for r in rows if r["base_hit"] or r["candidate_hit"]),key=lambda r:(r["payout"],r["key"]),default=None)
        return {"all":stats(rows),"largest_removed":list(mx["key"]) if mx else None,
                "without_largest":stats([r for r in rows if r is not mx])}
    return {"flow":dict(counts),
            "recommended":paired([r for r in pairs if r["state"]=="bet"]),
            "skipped":paired([r for r in pairs if r["state"]=="skip"]),
            "by_day":{d:{s:stats([r for r in pairs if r["key"][0]==d and r["state"]==s]) for s in ("bet","skip")}
                      for d in sorted({r["key"][0] for r in pairs})}}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--repo", default=".")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--forecasts", type=Path, required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--settled", type=Path)
    g.add_argument("--settled-ref")
    s.add_argument("--repo", default=".")
    a = ap.parse_args()
    if a.cmd == "freeze":
        config = json.loads(a.input.read_text(encoding="utf-8"))
        days = {m["day"] for m in config["rows"]}
        for d in days:
            date.fromisoformat(d)
        snapshots = {}
        for m in config["rows"]:
            k = m["ref"],m["day"]
            if k not in snapshots:
                snapshots[k] = json.loads(read(a.repo,k[0],f"work/pred_detail/{k[1]}.json"))
        source = []
        for ref in dict.fromkeys(config["log_refs"]):
            source.extend(json.loads(l) for l in read(a.repo,ref,"work/live_log.jsonl").splitlines() if l.strip())
        unique = {json.dumps(v,sort_keys=True): v for v in source if v.get("day") in days}
        rows = list(disclosed(unique.values(),((m,snapshots[m["ref"],m["day"]][f'{m["jcd"]}-{m["rno"]}']) for m in config["rows"])))
        a.out.write_text(json.dumps(rows,sort_keys=True,ensure_ascii=False)+"\n",encoding="utf-8")
        print(json.dumps({"eligible":len(rows),"recommendations":sum(r["state"]=="bet" for r in rows),"swaps":sum(r["base"]!=r["candidate"] for r in rows)}))
    else:
        inp = a.settled.read_text(encoding="utf-8") if a.settled else read(a.repo,a.settled_ref,"work/live_record.json")
        print(json.dumps(evaluate(json.loads(a.forecasts.read_text(encoding="utf-8")),json.loads(inp)["races"]),ensure_ascii=False,indent=2,sort_keys=True))

if __name__ == "__main__":
    main()
