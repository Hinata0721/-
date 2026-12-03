"""（調査用・2026-12-03）スマホ版の直前情報ページにレース番号を付けて、オリジナル展示（一周・まわり足・直線）が出るかを確かめる。
1サイト1ページ（下関だけ共通スクリプトも1つ）、間を2秒、curl の標準の名乗り。結果は checks/venue_probe5.txt"""
import re, sys
from check_venue_pages import SITES, text
from check_venue_probe import get, EXCLUDE
day = sys.argv[1] if len(sys.argv) > 1 and len(sys.argv[1]) == 8 else None
only = [int(x) for x in sys.argv[1:] if len(x) <= 2] or [j for j in SITES if j not in EXCLUDE]
for j in only:
    if j in EXCLUDE: continue
    base = SITES[j]
    u = base + "/sp/index.php?page=yosou-cyokuzen&race=1" + (f"&day={day}" if day else "")
    h, code, eff = get(u); t = text(h)
    i = t.find("一周"); k = t.find("まわり")
    print(f"\n## {j:02d} {u} → {code} {eff if eff != u else ''} 長さ{len(t)} 一周:{t.count('一周')} まわり:{t.count('まわり')} 直線:{t.count('直線')} 待ち:{t.count('しばらくお待ち')}", flush=True)
    if i >= 0: print("   ", re.sub(r"[一-龥ぁ-んァ-ヶー々]{2,}\s[一-龥ぁ-んァ-ヶー々]{1,}", "（名前）", t[max(0,i-60):i+260]))
    if j == 19:
        hj, cj, ej = get(base + "/sp/common/js/common.js")
        for m in list(re.finditer(r"tab_race|data\(['\"]race|race=", hj))[:4]:
            print("   [common.js] …" + re.sub(r"\s+", " ", hj[max(0,m.start()-200):m.start()+400]) + "…")
