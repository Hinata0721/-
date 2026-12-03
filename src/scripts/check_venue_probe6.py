"""（調査用・2026-12-03）スマホ版トップの読み込み用スクリプト（getYosou.js）から、直前情報の読み込み先と渡す値の名前だけを調べる。
下関・若松の2ファイル、間を2秒、curl の標準の名乗り。結果は checks/venue_probe6.txt"""
import re
from check_venue_pages import SITES
from check_venue_probe import get
for j in (19, 20):
    u = SITES[j] + "/sp/page/top/js/getYosou.js?1"
    h, code, eff = get(u)
    print(f"\n## {j:02d} {u} → {code} 長さ{len(h)}")
    for line in h.splitlines():
        if re.search(r"url|ajax|\.load|\.get\(|\.post\(|race|day|run|page=|cyokuzen|original|tenji|\.php|data\s*:", line, re.I):
            print("   ", line.strip()[:240])
