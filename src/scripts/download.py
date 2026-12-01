import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
import datetime, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

start = datetime.date(2024, 1, 1)
end = datetime.date(2026, 11, 30)
BASE = "https://www1.mbrace.or.jp/od2"

def job(args):
    kind, d = args
    ym = d.strftime("%Y%m")
    fn = f"{kind.lower()}{d.strftime('%y%m%d')}.lzh"
    out = ROOT + f"/raw/{kind}/{fn}"
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return "skip"
    url = f"{BASE}/{kind}/{ym}/{fn}"
    r = subprocess.run(["curl", "-s", "-f", "-m", "60", "-o", out, url])
    time.sleep(0.2)
    if r.returncode != 0:
        if os.path.exists(out):
            os.remove(out)
        return f"fail {url}"
    return "ok"

days = []
d = start
while d <= end:
    days.append(d)
    d += datetime.timedelta(days=1)
jobs = [(k, d) for d in reversed(days) for k in ("K", "B")]
with ThreadPoolExecutor(16) as ex:
    res = list(ex.map(job, jobs))
from collections import Counter
print(Counter(r.split()[0] for r in res))
for r in res:
    if r.startswith("fail"):
        print(r)
