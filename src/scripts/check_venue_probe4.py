"""（調査用・2026-12-03）スマホ版直前情報ページの「オリジナル展示」部分がどこから読み込まれるかを、ページのつくり（スクリプトと周りのタグ）だけ見て調べる。
1サイト1〜2ページ、間を2秒、curl の標準の名乗り。結果は checks/venue_probe4.txt（データ本体は残さない）"""
import re, sys, urllib.parse as up
from check_venue_pages import SITES
from check_venue_probe import get, EXCLUDE
only = [int(x) for x in sys.argv[1:]] or [5, 14, 19, 11]
for j in only:
    if j in EXCLUDE: continue
    base = SITES[j]; print(f"\n######## {j:02d} {base}", flush=True)
    h, code, eff = get(base + "/sp/index.php?page=yosou-cyokuzen")
    i = h.find("オリジナル")
    frag = re.sub(r">\s*[^<]{1,200}\s*<", "><", h[max(0, i-1500):i+1500]) if i >= 0 else ""
    print("--- オリジナル付近のタグ（文字は除く）:\n", re.sub(r"\s+", " ", frag)[:3000])
    for s in re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", h, re.S):
        s = re.sub(r"\s+", " ", s)
        if re.search(r"ajax|load\(|fetch|\.php|getJSON|race|tenji|original|cyokuzen", s, re.I): print("--- スクリプト:", s[:1500])
    srcs = list(dict.fromkeys(up.urljoin(eff, x) for x in re.findall(r'<script[^>]+src=["\']([^"\']+)["\']', h)))
    print("--- 外部スクリプト:", " | ".join(srcs))
    for v in [x for x in srcs if up.urlparse(x).netloc == up.urlparse(base).netloc and re.search(r"yosou|cyokuzen|tenji|common|main", x)][:1]:
        hj, cj, ej = get(v)
        for m in re.finditer(r"(ajax|\.load\(|\.get\(|\.post\(|fetch\(|getJSON|url\s*:)", hj):
            print(f"   [{v.rsplit('/',1)[-1]}] …{re.sub(chr(10),' ',hj[max(0,m.start()-200):m.start()+300])}…")
