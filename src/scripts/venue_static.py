"""公式の場データ（boatrace.jp/owpc/pc/data/stadium）から水質・干満差を取って work/venue_static.json に保存する。"""
import json, os, re, subprocess, warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
out = {}
for j in range(1, 25):
    r = subprocess.run(["curl", "-s", "-f", "-m", "60", f"https://www.boatrace.jp/owpc/pc/data/stadium?jcd={j:02d}"], capture_output=True)
    t = BeautifulSoup(r.stdout.decode("utf-8", "replace"), "lxml").get_text(" ", strip=True)
    m1 = re.search(r"水質\s*(\S+)", t); m2 = re.search(r"干満差\s*(\S+)", t); m3 = re.search(r"モーター\s*(\S+)\s*水質", t)
    out[j] = dict(water=m1.group(1) if m1 else None, tide=m2.group(1) if m2 else None, motor=m3.group(1) if m3 else None)
os.makedirs(f"{ROOT}/work", exist_ok=True)
json.dump(out, open(f"{ROOT}/work/venue_static.json", "w"), ensure_ascii=False, indent=1)
print("venue_static.json", sum(1 for v in out.values() if v["water"]), "/ 24")
