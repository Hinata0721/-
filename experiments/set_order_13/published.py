"""公開証拠を先に固定し、後で固定キーだけを採点する。旧12/10試験とは別入口。"""
import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

from archive import ROOT
from parse import parse_b, parse_k
from study import COMBOS, day_picks, evaluate, valid

JST = timezone(timedelta(hours=9))
NS = 10**9
WEIGHTS = Path(__file__).with_name("weights.json")
PIN = "7f6b0c17e68f6f15bf84ea880e76c3bc4940d010ebdd73ce01a56259f6f81268"
TIERS = ["本命"] * 3 + ["抑え"] * 5 + ["穴"] * 5


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def loads(raw):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "JSON内のキーが重複")
        return obj
    return json.loads(raw, object_pairs_hook=unique)


def daycheck(day):
    require(isinstance(day, str) and re.fullmatch(r"20\d\d-\d\d-\d\d", day)
            and date.fromisoformat(day).isoformat() == day and day > "2026-11-30",
            "日付の形式または学習期間との重複")


def stamp(s, day):
    # GitHub の小数7桁目も落とさない。境界を100ns越えた公開は不採用。
    m = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:[0-5]\d)", s)
    require(m, "タイムゾーン付きISO時刻が必要")
    t = datetime.fromisoformat(m[1] + m[3].replace("Z", "+00:00"))
    require(t.astimezone(JST).date().isoformat() == day, "対象の日本日付と不一致")
    return int(t.timestamp()) * NS + int((m[2] or "").ljust(9, "0"))


def cutoff(day, deadline):
    require(re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", deadline), "締切不正")
    return stamp(f"{day}T{deadline}:00+09:00", day) - 300 * NS


def key(r):
    j, n = r["jcd"], r["rno"]
    require(type(j) is int and 1 <= j <= 24 and type(n) is int and 1 <= n <= 12, "場/R不正")
    return j, n


def lineup(rows):
    pairs = sorted((r["lane"], r["toban"]) for r in rows)
    if ([i for i, _ in pairs] != list(range(1, 7)) or len({n for _, n in pairs}) != 6
            or any(type(n) is not int or n <= 0 for _, n in pairs)):
        return None
    return digest(json.dumps(pairs).encode())


def ledger(meta):
    day = meta["day"]
    daycheck(day)
    require(re.fullmatch("[0-9a-f]{40}", meta["source_ref"]), "入力元コミットを固定する")
    through = stamp(meta["coverage_through"], day)
    require(meta["complete_from_midnight"] is True, "公開履歴に未調査の空白あり")
    records, refs, jobs, times = [], set(), set(), set()
    for receipt in meta["releases"]:
        ref = receipt["ref"]
        ids = receipt["worker_run"], receipt["worker_job"]
        require(re.fullmatch("[0-9a-f]{8,40}", ref) and ref not in refs, "公開版が不正・重複")
        require(all(re.fullmatch("[1-9][0-9]*", v) for v in ids) and ids not in jobs, "Worker証拠不正・重複")
        push = stamp(receipt["pushed_at"], day)
        require(push not in times and push <= through, "push時刻が重複または確認範囲外")
        verified = receipt["verified_at"]
        if verified is not None:
            require(receipt.get("worker_status") == "success" and receipt.get("worker_ref") == ref,
                    "Worker確認が別版または失敗")
            verified = stamp(verified, day)
            require(push <= verified <= through and re.fullmatch("[0-9a-f]{64}", receipt["detail_sha256"]),
                    "公開確認順または明細ハッシュ不正")
        else:
            require(receipt.get("worker_status") in ("skipped", "unknown", "mismatch", "failure"),
                    "未確認の理由が不明")
        refs.add(ref)
        jobs.add(ids)
        times.add(push)
        records.append((push, verified, receipt))
    records.sort()
    # 確認が逆転した場合、どちらが表示されていたかを推測しない。
    verified = [v for _, v, _ in records if v is not None]
    require(verified == sorted(set(verified)), "公開確認順に曖昧さあり")
    return through, records


def active(records, limit):
    """Only a verified site change supersedes an older one; a Git push alone does not."""
    why = "no_release"
    for push, checked, rec in reversed(records):
        if push > limit:
            continue
        if checked is None and rec["worker_status"] != "skipped":
            return None, "ambiguous_release"
        if checked is None or checked > limit:
            # Verified late or explicitly not deployed. Keep looking for the live version.
            why = "not_verified_by_cutoff"
            continue
        return (push, checked, rec), None
    return None, why


def match(r, line):
    if not valid(r, "2.2"):
        if r.get("grade") != "一般":
            return "not_ordinary_or_unknown"
        if r.get("model") != "main":
            return "preliminary"
        if type((r.get("wx") or {}).get("wind")) not in (float, int):
            return "missing_wind"
        if r["wx"]["wind"] > 4:
            return "wind_over_4"
        return "invalid_engine_or_tickets"
    if ("wind" in line and line["wind"] != r["wx"]["wind"]) or any(
            r.get(k) != line.get(k) for k in
           ("at", "model", "state", "grade", "deadline", "pick", "skip_kind", "skip_reason")):
        return "detail_mismatch"
    for k in ("engine", "engine13", "version", "wx"):
        if k in line and r[k] != line[k]:
            return "detail_mismatch"
    tickets = line.get("tickets") or []
    if ([t.get("combo") for t in tickets] != r["combos"]
            or [t.get("tier") for t in tickets] != TIERS):
        return "ticket_or_tier_mismatch"
    return None


def freeze_day(model, meta, evidence, root=ROOT):
    through, releases = ledger(meta)
    day = meta["day"]
    path = root / "raw/B" / ("b" + day.replace("-", "")[2:] + ".lzh")
    program, boats = parse_b(str(path))
    schedule, groups = {}, defaultdict(list)
    for r in program:
        k = key(r)
        require(k not in schedule and r["date"] == day, "番組の日付・重複")
        schedule[k] = r["deadline"]
    require(schedule, "番組なし")
    for b in boats:
        require(b["date"] == day, "出走表の日付不一致")
        groups[key(b)].append(b)
    log = (root / "snapshots/live_log" / (day + ".jsonl")).read_bytes()
    index = {}
    for raw in log.splitlines():
        if not raw.strip():
            continue
        r = loads(raw)
        code = (key(r), stamp(r["at"], day))
        require(code not in index and r["day"] == day, "ログの日付・重複")
        index[code] = r
    picks = day_picks(model, day, root)
    cache, rows, excluded = {}, [], []
    for k, deadline in sorted(schedule.items()):
        race = [day, *k]
        limit = cutoff(day, deadline)
        def omit(why):
            excluded.append({"key": race, "reason": why})
        if through < limit:
            omit("cutoff_not_covered")
            continue
        current, reason = active(releases, limit)
        if not current:
            omit(reason)
            continue
        push, _, receipt = current
        ref = receipt["ref"]
        if ref not in cache:
            file = evidence / day / (ref + ".json")
            if not file.exists():
                cache[ref] = {}
            else:
                raw = file.read_bytes()
                require(digest(raw) == receipt["detail_sha256"], "公開版ハッシュ不一致")
                cache[ref] = loads(raw)
        line = cache[ref].get(f"{k[0]}-{k[1]}")
        if not line or not line.get("at"):
            omit("no_published_detail")
            continue
        require(line.get("day", day) == day and line.get("jcd", k[0]) == k[0]
                and line.get("rno", k[1]) == k[1], "明細キーが不一致")
        issue = stamp(line["at"], day)
        r = index.get((k, issue))
        if r is None or issue > push or r["deadline"] != deadline:
            omit("no_exact_timely_log")
            continue
        why = match(r, line)
        if why:
            omit(why)
            continue
        roster = lineup(groups[k])
        if not roster or k not in picks:
            omit("missing_card")
            continue
        rows.append({"key": race, "state": r["state"], "base": r["combos"],
                     "new": sum(picks[k].values(), []), "roster": roster,
                     "ref": ref, "at": r["at"], "deadline": deadline, "wind": r["wx"]["wind"]})
    return {"source": meta, "card_sha256": digest(path.read_bytes()), "log_sha256": digest(log),
            "scheduled": len(schedule), "forecasts": rows, "excluded": excluded,
            "coverage": dict(Counter(e["reason"] for e in excluded))}


def freeze(manifest, evidence, root=ROOT):
    weights = WEIGHTS.read_bytes()
    require(digest(weights) == PIN, "モデルが凍結版と異なる")
    days = manifest["days"]
    require(manifest["schema"] == 1 and days and len({r["day"] for r in days}) == len(days),
            "空または重複した日別台帳")
    return {"schema": 1, "weights_sha256": PIN, "days": [
        freeze_day(loads(weights), m, evidence, root) for m in sorted(days, key=lambda v: v["day"])]}


def validate(frozen):
    require(frozen["schema"] == 1 and frozen["weights_sha256"] == PIN and frozen["days"], "凍結版不正")
    result = {}
    for block in frozen["days"]:
        meta = block["source"]
        day = meta["day"]
        through, releases = ledger(meta)
        require(day not in result, "採点日重複")
        seen = set()
        for r in block["forecasts"] + block["excluded"]:
            d, j, n = r["key"]
            k = key({"jcd": j, "rno": n})
            require(d == day and k not in seen, "凍結キーの日付違い・重複")
            seen.add(k)
        require(len(seen) == block["scheduled"] > 0, "予定件数の不一致")
        for r in block["forecasts"]:
            limit = cutoff(day, r["deadline"])
            last, _ = active(releases, limit)
            require(last and last[2]["ref"] == r["ref"] and last[1] is not None
                    and stamp(r["at"], day) <= last[0] <= last[1] <= limit <= through, "公開証拠不正")
            require(r["state"] in ("bet", "skip") and type(r["wind"]) in (int, float)
                    and 0 <= r["wind"] <= 4 and re.fullmatch("[0-9a-f]{64}", r["roster"]), "条件不正")
            for tag in ("base", "new"):
                t = r[tag]
                require(len(t) == len(set(t)) == 13 and set(t) <= COMBOS, "13点不正")
        result[day] = block["forecasts"]
    return result


def score(raw, expected_sha256, root=ROOT):
    require(digest(raw) == expected_sha256, "事前記録した凍結ファイルのSHA-256と不一致")
    frozen = loads(raw)
    days = validate(frozen)  # 全件を検査してから初めて結果を開く
    rows, final, audit = [], {}, {}
    for block in frozen["days"]:
        day = block["source"]["day"]
        targets = {tuple(r["key"][1:]): r for r in days[day]}
        rows.extend(targets.values())
        audit[day] = {"scheduled": block["scheduled"], "frozen": len(targets),
                      "excluded": block["coverage"], "missing_result": len(targets)}
        if not targets:
            continue
        path = root / "raw/K" / ("k" + day.replace("-", "")[2:] + ".lzh")
        if not path.is_file():
            continue
        races, boats = parse_k(str(path))
        groups, seen = defaultdict(list), set()
        for b in boats:
            if key(b) in targets and b["date"] == day:
                groups[key(b)].append(b)
        for r in races:
            k = key(r)
            if k not in targets:
                continue
            require(r["date"] == day and k not in seen, "結果の日付違い・重複")
            seen.add(k)
            if (lineup(groups[k]) == targets[k]["roster"] and r["tri"] in COMBOS
                    and type(r["tri_pay"]) is int and r["tri_pay"] > 0):
                final[day, *k] = (r["tri"], r["tri_pay"])
                audit[day]["missing_result"] -= 1
    return {"frozen_sha256": expected_sha256, "coverage": audit, "paired": evaluate(rows, final)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("manifest", type=Path)
    f.add_argument("--evidence", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("frozen", type=Path)
    s.add_argument("--sha256", required=True)
    a = p.parse_args()
    if a.cmd == "freeze":
        result = freeze(loads(a.manifest.read_bytes()), a.evidence)
        validate(result)
    else:
        result = score(a.frozen.read_bytes(), a.sha256)
    raw = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    sys.stdout.buffer.write(raw)
    if a.cmd == "freeze":
        print("frozen SHA-256:", digest(raw), file=sys.stderr)


if __name__ == "__main__":
    main()
