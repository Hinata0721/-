import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
import datetime, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor
BASE = "https://www1.mbrace.or.jp/od2"
ranges = [(datetime.date(2022, 1, 1), datetime.date(2022, 12, 31)), (datetime.date(2023, 6, 1), datetime.date(2023, 12, 31))]
def job(a):
    kind, d = a
    fn = f"{kind.lower()}{d.strftime('%y%m%d')}.lzh"; out = ROOT + f"/raw/{kind}/{fn}"
    if os.path.exists(out) and os.path.getsize(out) > 0: return "skip"
    r = subprocess.run(["curl", "-s", "-f", "-m", "60", "-o", out, f"{BASE}/{kind}/{d.strftime('%Y%m')}/{fn}"])
    if r.returncode != 0:
        if os.path.exists(out): os.remove(out)
        return "fail"
    return "ok"
jobs = []
for s, e in ranges:
    d = s
    while d <= e:
        jobs += [("K", d), ("B", d)]; d += datetime.timedelta(days=1)
with ThreadPoolExecutor(16) as ex:
    res = list(ex.map(job, jobs))
from collections import Counter; print(Counter(res))
