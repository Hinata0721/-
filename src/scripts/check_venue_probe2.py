"""（調査用・2026-12-03）各場のスマホ版の直前情報ページ（サイト自身のページ）の形を調べる。
1サイトあたり最大5ページ、間を2秒、curl の標準の名乗り。浜名湖・宮島・大村は対象外。結果は checks/venue_probe2.txt"""
import re, sys, time, urllib.parse as up
from check_venue_pages import SITES, text
from check_venue_probe import get, EXCLUDE
def snip(t, keys=("周回","一周","1周","まわり","回り足","直線","展示")):
    out = []
    for k in keys:
        i = t.find(k)
        if i >= 0: out.append(f"〔{k}〕…{t[max(0,i-150):i+350]}…")
        if len(out) >= 2: break
    return out
only = [int(x) for x in sys.argv[1:]] or [j for j in SITES if j not in EXCLUDE]
for j in only:
    if j in EXCLUDE: continue
    base = SITES[j]; print(f"\n######## {j:02d} {base}", flush=True)
    if j in (3, 8):
        h, code, eff = get(base + "/modules/yosou/"); print(f"- 403の中身 {code}: {text(h)[:200]}")
    u = base + "/sp/index.php?page=yosou-cyokuzen"
    h, code, eff = get(u); t = text(h)
    print(f"- 直前 {u} → {code} {eff} 長さ{len(t)}")
    for s in snip(t): print("  ", s)
    races = list(dict.fromkeys(up.urljoin(eff, x) for x in re.findall(r'href=["\']([^"\']*cyokuzen[^"\']*race=\d+[^"\']*)["\']', h)))
    print("   レース別リンク:", " | ".join(races[:14]))
    js = list(dict.fromkeys(up.urljoin(eff, x) for x in re.findall(r'src=["\']([^"\']*(?:yosou|cyokuzen|getYosou)[^"\']*\.js[^"\']*)["\']', h)))
    print("   JS:", " | ".join(js))
    n = 1
    if races and "nokaisai" not in eff:
        h2, c2, e2 = get(races[0]); t2 = text(h2); n += 1
        print(f"- 1R {races[0]} → {c2} 長さ{len(t2)}")
        for s in snip(t2): print("  ", s)
        print("   本文先頭:", t2[:900])
    for v in js[:3]:
        if n >= 5: break
        hj, cj, ej = get(v); n += 1
        eps = list(dict.fromkeys(re.findall(r'["\']([^"\'\s]*(?:\.php|\.json|ajax|api)[^"\'\s]*)["\']', hj)))
        print(f"- JS {v} → {cj} 長さ{len(hj)} 取得先: {' | '.join(eps[:15])}")
