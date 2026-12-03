"""（調査用・2026-12-03）各場の公式サイトで、オリジナル展示（一周・まわり足・直線）のページと、サイトの利用条件のページを探す。
トップページのリンクから候補を選び、1サイトあたり最大12ページ、間を2秒あけて取る。結果は checks/venue_pages.txt"""
import re, sys, time, subprocess, urllib.parse as up
SITES = {1:"https://www.kiryu-kyotei.com",2:"https://www.boatrace-toda.jp",3:"https://www.boatrace-edogawa.com",4:"https://www.heiwajima.gr.jp",
 5:"https://www.boatrace-tamagawa.com",6:"https://www.boatrace-hamanako.jp",7:"https://www.gamagori-kyotei.com",8:"https://www.boatrace-tokoname.jp",
 9:"https://www.boatrace-tsu.com",10:"https://www.boatrace-mikuni.jp",11:"https://www.boatrace-biwako.jp",12:"https://www.boatrace-suminoe.jp",
 13:"https://www.boatrace-amagasaki.jp",14:"https://www.n14.jp",15:"https://www.marugameboat.jp",16:"https://www.kojimaboat.jp",
 17:"https://www.boatrace-miyajima.com",18:"https://www.boatrace-tokuyama.jp",19:"https://www.boatrace-shimonoseki.jp",20:"https://www.wmb.jp",
 21:"https://www.boatrace-ashiya.com",22:"https://www.boatrace-fukuoka.com",23:"https://www.boatrace-karatsu.jp",24:"https://omurakyotei.jp"}
KEY = re.compile(r"(tenji|original|chokuzen|before|yosou|data|race|展示|直前|規約|ポリシー|著作|免責|ご利用|利用|サイト)", re.I)
def get(u):
    time.sleep(2)
    r = subprocess.run(["curl","-sS","-m","25","-L","-A","Mozilla/5.0 (compatible; yoso-site-check; +https://github.com/Hinata0721/-)",u],capture_output=True)
    b = r.stdout
    for enc in ("utf-8","cp932","euc-jp"):
        try: return b.decode(enc)
        except UnicodeDecodeError: pass
    return b.decode("utf-8","replace")
def text(h): return re.sub(r"\s+"," ",re.sub(r"<[^>]+>"," ",re.sub(r"(?is)<(script|style).*?</\1>"," ",h)))
only = [int(x) for x in sys.argv[1:]] or list(SITES)
for j in only:
    base = SITES[j]; print(f"\n######## {j:02d} {base}", flush=True)
    top = get(base + "/")
    links = []
    for href, lab in re.findall(r'<a[^>]+href="([^"#]+)"[^>]*>(.*?)</a>', top, re.S):
        lab = text(lab).strip()[:30]; u = up.urljoin(base + "/", href)
        if up.urlparse(u).netloc != up.urlparse(base).netloc: continue
        if KEY.search(href + lab): links.append((u, lab))
    seen = set(); cand = []
    for u, lab in links:
        if u in seen: continue
        seen.add(u); cand.append((u, lab))
    pri = sorted(cand, key=lambda x: (0 if re.search(r"展示|tenji|original|直前|chokuzen|before", x[0]+x[1], re.I) else (1 if re.search(r"規約|著作|免責|ご利用|サイト|policy", x[0]+x[1], re.I) else 2)))
    print("候補リンク:", " | ".join(f"{l}={u}" for u, l in pri[:25]))
    for u, lab in pri[:12]:
        h = get(u); t = text(h)
        hits = {k: t.count(k) for k in ("一周","1周","まわり足","回り足","直線","展示タイム","転載","複製","禁止","自動","スクレイピング","クローラ")}
        hits = {k: v for k, v in hits.items() if v}
        print(f"- {lab} {u} 長さ{len(t)} {hits}")
        for k in ("転載","複製","スクレイピング","自動","クローラ"):
            for m in re.finditer(k, t):
                print("   …" + t[max(0, m.start()-80):m.start()+80] + "…"); break
