"""2019〜2021年の公式の成績（K）と番組表（B）を取る（2027-01-02、ユーザー「足して試して」。学習量の確認だけに使う）。
download.py と同じ公式のダウンロード（mbrace od2）。公式に負担をかけないよう、同時2本・1本ごとに1.5秒あけ、断られたら止める。"""
import datetime as dt, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = os.environ.get("YOSO_ROOT", os.getcwd()); BASE = "https://www1.mbrace.or.jp/od2"
a = dt.date.fromisoformat(os.environ.get("OLD_FROM", "2019-01-01")); b = dt.date.fromisoformat(os.environ.get("OLD_TO", "2021-12-31"))
stop = [False]
def job(arg):
    kind, d = arg
    fn = f"{kind.lower()}{d.strftime('%y%m%d')}.lzh"; out = f"{ROOT}/raw/{kind}/{fn}"
    if os.path.exists(out) and os.path.getsize(out) > 0: return "skip"
    if stop[0]: return "held"
    url = f"{BASE}/{kind}/{d.strftime('%Y%m')}/{fn}"
    for t in range(2):
        r = subprocess.run(["curl", "-s", "-f", "-m", "60", "-o", out, "-w", "%{http_code}", url], capture_output=True, text=True)
        time.sleep(1.5)
        code = r.stdout.strip()
        if r.returncode == 0 and os.path.getsize(out) > 0: return "ok"
        if os.path.exists(out): os.remove(out)
        if code in ("403", "429"): stop[0] = True; return f"refused {code} {url}"
        if code == "404": return f"none {url}"
        time.sleep(5)
    return f"fail {code} {url}"
os.makedirs(f"{ROOT}/raw/K", exist_ok=True); os.makedirs(f"{ROOT}/raw/B", exist_ok=True)
days = [a + dt.timedelta(n) for n in range((b - a).days + 1)]
with ThreadPoolExecutor(2) as ex: res = list(ex.map(job, [(k, d) for d in days for k in ("K", "B")]))
from collections import Counter
print(Counter(r.split()[0] for r in res)); [print(r) for r in res if r.split()[0] not in ("ok", "skip")]
sys.exit(1 if stop[0] else 0)
