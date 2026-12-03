"""（調査用・2026-12-03）スマホ版の直前情報ページにある「オリジナル展示」タブのリンクと、1レース分の中身の形を調べる。
1サイトあたり最大3ページ、間を2秒、curl の標準の名乗り。浜名湖・宮島・大村は対象外。結果は checks/venue_probe3.txt"""
import re, sys, html, urllib.parse as up
from check_venue_pages import SITES, text
from check_venue_probe import get, EXCLUDE
only = [int(x) for x in sys.argv[1:]] or [j for j in SITES if j not in EXCLUDE]
for j in only:
    if j in EXCLUDE: continue
    base = SITES[j]; print(f"\n######## {j:02d} {base}", flush=True)
    u = base + "/sp/index.php?page=yosou-cyokuzen"
    h, code, eff = get(u)
    tabs = []
    for href, lab in re.findall(r'<a[^>]+href=["\']([^"\']*page=yosou[^"\']*)["\'][^>]*>(.*?)</a>', h, re.S):
        tabs.append((html.unescape(up.urljoin(eff, href)), text(lab).strip()[:20]))
    tabs = list(dict.fromkeys(tabs))
    print(f"- 直前 {code} {eff}"); print("   タブ・リンク:", " | ".join(f"{l}={v}" for v, l in tabs[:40]))
    orig = [v for v, l in tabs if "オリジナル" in l or re.search(r"original|tenji", v, re.I)]
    for v in orig[:2]:
        h2, c2, e2 = get(v); t2 = text(h2)
        i = max(t2.find("一周"), t2.find("周回"), t2.find("まわり"))
        print(f"- オリジナル展示 {v} → {c2} {e2} 長さ{len(t2)}")
        print("   中身:", t2[max(0, i-300):i+500] if i >= 0 else t2[:300])
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", h2, re.S)
        print("   表の行数:", len(rows), " 例:", " / ".join(text(r).strip()[:80] for r in rows[:4]))
