import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
import json, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ROOT + "/src/scripts")
from scrape_official import fetch
jobs = [tuple(j) for j in json.load(open(ROOT + "/work/missing_v2.json"))]
with ThreadPoolExecutor(20) as ex:
    res = list(ex.map(lambda j: fetch(*j) is not None, jobs))
print("ok", sum(res), "fail", len(res) - sum(res))
