"""Inventory the saved B/K archives. No network or production entry points."""
import ctypes as ct
import ctypes.util
import csv
import gzip
import json
import re
import unicodedata
from collections import Counter, defaultdict

from common import ROOT, key, combo_ok

# libarchive is present on ordinary Linux distributions. lhafile is the repo dependency.
try:
    import lhafile
except ImportError:
    lhafile = None


def library():
    lib = ct.CDLL(ctypes.util.find_library("archive"))
    ptr = ct.c_void_p
    for name, args, result in [
        ("new", [], ptr), ("support_format_lha", [ptr], ct.c_int),
        ("open_filename", [ptr, ct.c_char_p, ct.c_size_t], ct.c_int),
        ("next_header", [ptr, ct.POINTER(ptr)], ct.c_int),
        ("data", [ptr, ptr, ct.c_size_t], ct.c_ssize_t), ("free", [ptr], ct.c_int),
    ]:
        fn = getattr(lib, "archive_read_" + name)
        fn.argtypes, fn.restype = args, result
    return lib


LIB = None if lhafile else library()


def read_lzh(path):
    if lhafile:
        archive = lhafile.Lhafile(str(path))
        raw = archive.read(archive.namelist()[0])
    else:
        archive = LIB.archive_read_new()
        try:
            header = ct.c_void_p()
            if (LIB.archive_read_support_format_lha(archive) or
                    LIB.archive_read_open_filename(archive, bytes(path), 65536) or
                    LIB.archive_read_next_header(archive, ct.byref(header))):
                raise ValueError(f"LZH header: {path}")
            buf = ct.create_string_buffer(65536)
            raw = bytearray()
            while (n := LIB.archive_read_data(archive, buf, len(buf))) > 0:
                raw.extend(buf.raw[:n])
            if n < 0:
                raise ValueError(f"LZH data: {path}")
        finally:
            LIB.archive_read_free(archive)
    return raw.decode("cp932", errors="replace")


def day_of(path):
    s = path.stem[1:]
    return f"20{s[:2]}-{s[2:4]}-{s[4:6]}"


# Same anchors and fixed widths as src/scripts/parse.py. Keep multiple settlements
# distinct instead of silently taking the first line of a dead heat.
HEADER = re.compile(r"^\s*(\d{1,2})R\s")
B_DEADLINE = re.compile(r"電話投票締切予定\s*(\d+:\d+)")
B_BOAT = re.compile(r"^([1-6]) (\d{4})(.{4})(\d{2})(.{2})(\d{2})([AB][12])(.*)$")
TRI = re.compile(r"^(?:3連単\s+)?([1-6]-[1-6]-[1-6])\s+(\d+)\s+人気")


def cards(path):
    venue, current = None, None
    records = {}
    day = day_of(path)
    for line in read_lzh(path).splitlines():
        if line[2:6] == "BBGN":
            venue, current = int(line[:2]), None
        elif "電話投票締切予定" in line:
            z = unicodedata.normalize("NFKC", line)
            h, dl = HEADER.match(z), B_DEADLINE.search(z)
            if venue and h and dl:
                current = (day, venue, int(h[1]))
                records[current] = (dl[1].zfill(5), {})
        elif current and (m := B_BOAT.match(line)):
            tail = m[8]
            try:
                values = tuple(float(tail[a:b]) for a, b in [(0,5),(5,11),(11,16),(16,22),(25,31),(34,40)])
            except ValueError:
                continue
            records[current][1][int(m[1])] = values
    return records


def settlements(path):
    day, current, venue = day_of(path), None, None
    races = defaultdict(list)
    continuation = False
    for line in read_lzh(path).splitlines():
        follows_tri = continuation
        continuation = False
        if line[2:6] == "KBGN":
            venue, current = int(line[:2]), None
        elif "R" in line[:6] or "Ｒ" in line[:6]:
            if (m := HEADER.match(unicodedata.normalize("NFKC", line))) and venue:
                current = day, venue, int(m[1])
        elif current and ("３連単" in line or "3連単" in line or follows_tri):
            z = unicodedata.normalize("NFKC", line).strip()
            if (m := TRI.match(z)) and combo_ok(m[1]) and int(m[2]) > 0:
                races[current].append((m[1], int(m[2])))
                continuation = True
    return races


def inventory():
    years = defaultdict(Counter)
    live_cards, live_results = {}, {}
    csv_results = defaultdict(dict)
    with gzip.open(ROOT / "data/results_all_races.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if combo_ok(r["tri"]) and float(r["tri_pay"] or 0) > 0:
                k = key(r, "date")
                csv_results[k[0]][k] = (r["tri"], int(float(r["tri_pay"])))
    paths = {kind: {day_of(p): p for p in (ROOT / "raw" / kind).glob("*.lzh")}
             for kind in ("B", "K")}
    day_files = {p.stem: p for p in (ROOT / "work/day_results").glob("*.json")}
    for day in sorted(set(paths["B"]) | set(paths["K"]) | set(csv_results) | set(day_files)):
        counts = years[day[:4]]
        b, k = paths["B"].get(day), paths["K"].get(day)
        card = cards(b) if b else {}
        full = {race for race, (_, lanes) in card.items() if len(lanes) == 6}
        raw = settlements(k) if k else {}
        # Multiple payouts are not single exact-order labels.
        ambiguous = {race for race, rows in raw.items() if len(set(rows)) != 1}
        result = {race: rows[0] for race, rows in raw.items() if race not in ambiguous}
        counts["csv_valid"] += len(csv_results[day])
        counts["K_valid"] += len(result)
        counts["multiple"] += len(ambiguous)
        counts["csv_only"] += len(csv_results[day].keys() - raw.keys())
        sources = [csv_results[day]]
        if day in day_files:
            sources.append({(day, *map(int, tag.split("-"))): (r["tri"], r["tri_pay"])
                            for tag, r in json.loads(day_files[day].read_text()).items()
                            if combo_ok(r.get("tri")) and r.get("tri_pay", 0) > 0})
        conflicts = set()
        for source in sources:
            for race, label in source.items():
                if race in result and result[race] != label:
                    conflicts.add(race)
                elif race not in ambiguous:
                    result[race] = label
        for race in conflicts:
            result.pop(race, None)
        counts["conflicting_result"] += len(conflicts)
        counts.update(B_days=int(bool(b)), K_days=int(bool(k)), B_races=len(card), B6=len(full),
                      result=len(result), B6_result=len(full & result.keys()),
                      result_without_B6=len(result.keys()-full))
        if day >= "2026-12-01":
            live_cards.update(card)
            live_results.update(result)
    return years, live_cards, live_results


def six_finishers(day):
    """Post-race sensitivity cohort. Requires all six numeric placings in the K file."""
    path = ROOT / "raw/K" / ("k" + day[2:].replace("-", "") + ".lzh")
    if not path.exists():
        return set()
    current, venue = None, None
    finish = defaultdict(dict)
    for line in read_lzh(path).splitlines():
        if line[2:6] == "KBGN":
            venue, current = int(line[:2]), None
        elif "H" in line and (m := HEADER.match(unicodedata.normalize("NFKC", line))) and venue:
            current = day, venue, int(m[1])
        elif current and (m := re.match(r"^\s+0([1-6])\s+([1-6])\s+\d{4}\s", line)):
            finish[current][int(m[2])] = int(m[1])
    return {k for k, lanes in finish.items() if set(lanes.values()) == set(range(1, 7))}
