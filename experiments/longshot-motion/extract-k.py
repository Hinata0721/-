#!/usr/bin/env python3
"""Extract archived result files only. Never fetches files from the network."""
import argparse
import ctypes as C
from ctypes.util import find_library
from datetime import datetime
import glob
import json
from pathlib import Path
import re
import sys
import unicodedata

HEADER = re.compile(r"^\s+(\d{1,2})R\s+.*?\s+H\d+m\s+\S+\s+風\s+\S+\s+(\d+)m\s+波\s+(\d+)cm")
FINISH = re.compile(r"^3連単\s+([1-6]-[1-6]-[1-6])\s+(\d+)\s+人気\s+(\d+)")
ARCHIVE = re.compile(r"k(\d{6})\.lzh$", re.I)

def read_archive(path):
    libpath = find_library("archive")
    if not libpath:
        raise RuntimeError("libarchive with LHA support is required")
    lib = C.CDLL(libpath)
    def use(name, types, ret=C.c_int):
        fun = getattr(lib, name); fun.argtypes = types; fun.restype = ret
        return fun
    arc = use("archive_read_new", [], C.c_void_p)()
    if not arc:
        raise RuntimeError("could not open libarchive")
    open_file = use("archive_read_open_filename", [C.c_void_p, C.c_char_p, C.c_size_t])
    next_header = use("archive_read_next_header", [C.c_void_p, C.POINTER(C.c_void_p)])
    data = use("archive_read_data", [C.c_void_p, C.c_void_p, C.c_size_t], C.c_ssize_t)
    error = use("archive_error_string", [C.c_void_p], C.c_char_p)
    free = use("archive_read_free", [C.c_void_p])
    try:
        for name in ("archive_read_support_filter_all", "archive_read_support_format_lha"):
            if use(name, [C.c_void_p])(arc) < -20:
                raise RuntimeError(f"{name} failed")
        if open_file(arc, str(path).encode(), 8192) < 0:
            raise RuntimeError(error(arc))
        ent = C.c_void_p()
        rc = next_header(arc, C.byref(ent))
        if rc != 0:
            raise RuntimeError(error(arc) or b"missing archive entry")
        buf = C.create_string_buffer(32768)
        chunks = []
        while (n := data(arc, buf, len(buf))) != 0:
            if n < 0:
                raise RuntimeError(error(arc))
            chunks.append(buf.raw[:n])
        return b"".join(chunks).decode("cp932", errors="replace")
    finally:
        free(arc)

def parse_text(txt, day):
    venue = pending = None
    rows = []
    for line in txt.splitlines():
        start = re.match(r"^(\d{2})KBGN", line)
        stop = re.match(r"^\d{2}KEND", line)
        if start or stop:
            venue = int(start.group(1)) if start else None
            pending = None
            continue
        if venue is None or not 1 <= venue <= 24:
            continue
        race = HEADER.match(line)
        if race:
            rno, wind, wave = map(int, race.groups())
            pending = {"day": day, "jcd": venue, "rno": rno, "wind": wind, "wave": wave, "outcomes": []} if 1 <= rno <= 12 else None
            if pending is not None:
                rows.append(pending)
            continue
        if pending is None:
            continue
        result = FINISH.match(unicodedata.normalize("NFKC", line.strip()))
        if result:
            combo, pay, popularity = result.groups()
            pay = int(pay)
            if len(set(combo.split("-"))) == 3 and pay > 0 and int(popularity) > 0:
                pending["outcomes"].append((combo, pay))
    out = []
    for row in rows:
        dedup = list(dict.fromkeys(row.pop("outcomes")))
        if len(dedup) == 1:
            row["result"], row["tri_pay"] = dedup[0]
            out.append(row)
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    p.add_argument("-o","--output",required=True)
    args=p.parse_args()
    files=sorted({Path(x) for token in args.paths for x in glob.glob(token)})
    if not files:
        p.error("no saved archive files")
    all_rows, coverage, errors, seen = [], {}, {}, set()
    for path in files:
        m=ARCHIVE.fullmatch(path.name)
        if not m:
            continue
        stamp=m.group(1)
        day=datetime.strptime("20"+stamp,"%Y%m%d").date().isoformat()
        try:
            rows=parse_text(read_archive(path),day)
        except Exception as e:
            errors[day]=str(e)
            continue
        unique=[(r["day"],r["jcd"],r["rno"]) for r in rows]
        if not rows or len(set(unique))!=len(rows) or any(k in seen for k in unique):
            errors[day]="empty or duplicate race keys"
            continue
        seen.update(unique);all_rows.extend(rows);coverage[day]=len(rows)
    out = {"races":all_rows,"coverage":coverage,"errors":errors}
    Path(args.output).write_text(json.dumps(out,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
    print(json.dumps({"races":len(all_rows),"days":len(coverage),"errors":errors},ensure_ascii=False))
    if not all_rows:
        return 2
    return 0

if __name__=="__main__":
    sys.exit(main())
