"""（調査用・2026-12-03）各場の公式サイトで、レースごとの直前情報・オリジナル展示ページの場所と形（HTMLに直接あるか、別の取得で読み込むか）を調べる。
1サイトあたり最大6ページ、間を2秒あけ、curl の標準の名乗りで取る。浜名湖・宮島・大村は利用条件により対象外。結果は checks/venue_probe.txt"""
import re, sys, time, subprocess, urllib.parse as up
from check_venue_pages import SITES, text
EXCLUDE = {6, 17, 24}
LINKPAT = re.compile(r"(cyokuzen|chokuzen|tenji|original|before|yosou|racelist|race_?no|rno=|race=|\brno\b|直前|展示)", re.I)
def get(u):
    time.sleep(2)
    r = subprocess.run(["curl","-sS","-m","25","-L","-w","\n__CODE__%{http_code} %{url_effective}",u],capture_output=True)
    b = r.stdout
    for enc in ("utf-8","cp932","euc-jp"):
        try: s = b.decode(enc); break
        except UnicodeDecodeError: s = None
    s = s or b.decode("utf-8","replace")
    m = re.search(r"\n__CODE__(\d+) (\S*)$", s)
    return (s[:m.start()] if m else s), (m.group(1) if m else "?"), (m.group(2) if m else u)
def show(base, u, lab, follow):
    h, code, eff = get(u); t = text(h)
    hits = {k: t.count(k) for k in ("一周","1周","周回","まわり足","回り足","直線","展示タイム","チルト","進入","直前")}
    hits = {k: v for k, v in hits.items() if v}
    print(f"- {lab} {u} → {code} {eff if eff != u else ''} 長さ{len(t)} {hits}", flush=True)
    links = []
    for href in re.findall(r'(?:href|src|action)\s*=\s*["\']([^"\'#]+)["\']', h):
        v = up.urljoin(u, href)
        if up.urlparse(v).netloc == up.urlparse(base).netloc and LINKPAT.search(v): links.append(v)
    for v in re.findall(r'["\']((?:/|https?://)[^"\'\s]+\.(?:php|json|htm|html)[^"\'\s]*)["\']', h):
        v = up.urljoin(u, v)
        if up.urlparse(v).netloc == up.urlparse(base).netloc and LINKPAT.search(v): links.append(v)
    links = list(dict.fromkeys(links))
    if links: print("   リンク:", " | ".join(links[:30]))
    for k in ("周回","一周","まわり足","直線"):
        i = t.find(k)
        if i >= 0: print(f"   〔{k}〕…{t[max(0,i-100):i+200]}…"); break
    return links
only = ([int(x) for x in sys.argv[1:]] or [j for j in SITES if j not in EXCLUDE]) if __name__ == "__main__" else []
for j in only:
    if j in EXCLUDE: continue
    base = SITES[j]; print(f"\n######## {j:02d} {base}", flush=True)
    n = 0; seen = set()
    queue = [(base + "/modules/yosou/?mode=cyokuzen", "直前(yosou)"), (base + "/modules/yosou/", "yosou"), (base + "/sp/", "スマホ")]
    while queue and n < 6:
        u, lab = queue.pop(0)
        if u in seen: continue
        seen.add(u); n += 1
        for v in show(base, u, lab, True):
            if re.search(r"cyokuzen|chokuzen|tenji|original|直前|展示|before", v, re.I) and v not in seen and len(queue) < 6:
                queue.append((v, "辿ったリンク"))
