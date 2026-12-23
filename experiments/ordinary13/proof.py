"""Retrieve an overwritten site detail from a commit made before the race closed."""
import bisect
import json
import subprocess
from datetime import datetime
from functools import lru_cache

from common import BASE, ROOT


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


@lru_cache(maxsize=1)
def commits():
    log = git("log", "--first-parent", "--format=%ct %H", "--grep=^refresh ",
              "--since=2026-12-04T00:00:00+09:00", BASE)
    rows = sorted((int(t), sha) for t, sha in (x.split() for x in log.decode().splitlines()))
    return [t for t, _ in rows], [sha for _, sha in rows]


def revisions(r, cutoff):
    times, shas = commits()
    start = datetime.fromisoformat(r["at"]).timestamp()
    return shas[bisect.bisect_left(times, start):bisect.bisect_left(times, cutoff.timestamp())]


@lru_cache(maxsize=12)
def details(sha, day):
    return json.loads(git("show", f"{sha}:work/pred_detail/{day}.json"))


def receipt(r, cutoff):
    for sha in revisions(r, cutoff):
        d = details(sha, r["day"]).get(f"{r['jcd']}-{r['rno']}", {})
        if d.get("at") == r["at"]:
            return d, sha
    return {}, ""
