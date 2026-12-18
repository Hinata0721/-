"""（調査用・2026-12-09）各場の公式サイトで、前検タイムと選手コメントのページの場所と表の形を調べる。
利用条件で除外の浜名湖・宮島・大村は取らない。1サイト最大5ページ、間を3秒、curl の標準の名乗り。
公開リポジトリなので、文章は書き出さない（表の見出しと数字だけ。文は[文N字]に置き換える）。結果は checks/zenken_check.txt"""
import re, sys, time, subprocess, urllib.parse as up
from check_venue_pages import SITES, text
EXCLUDE = {6, 17, 24}
KEY = re.compile(r"(前検|コメント|談話|timerank|comment|zenken)", re.I)
def get(u):
    time.sleep(3)
    r = subprocess.run(["curl", "-sS", "-m", "25", "-L", "-w", "\n__CODE__%{http_code}", u], capture_output=True)
    b = r.stdout; m = re.search(rb"\n__CODE__(\d+)$", b)
    code = m.group(1).decode() if m else "?"; b = b[:m.start()] if m else b
    for enc in ("utf-8", "cp932", "euc-jp"):
        try: return code, b.decode(enc)
        except UnicodeDecodeError: pass
    return code, b.decode("utf-8", "replace")
def cell(s):
    s = text(s).strip()
    if re.fullmatch(r"[\d.:\-/%() 　]{1,12}", s) or s in ("", "-"): return s
    if len(s) <= 6 and re.fullmatch(r"[\wぁ-んァ-ン一-龥・]+", s) and not re.search(r"[ぁ-ん]{3,}", s): return s  # 見出しなど短い語
    return f"[文{len(s)}]"
def tables(h):
    out = []
    for t in re.findall(r"(?is)<table.*?</table>", h):
        rows = re.findall(r"(?is)<tr.*?</tr>", t)
        if len(rows) < 3: continue
        cells = [[cell(c) for c in re.findall(r"(?is)<t[hd][^>]*>(.*?)</t[hd]>", r)] for r in rows]
        out.append((len(rows), cells[:3]))
    return out
def show(base, u, lab):
    code, h = get(u); t = text(h)
    kw = {k: t.count(k) for k in ("前検", "コメント", "出足", "伸び", "回り足", "行き足", "号機", "複製", "転載", "禁止")}
    print(f"- {lab} {u} → {code} 長さ{len(t)} {({k: v for k, v in kw.items() if v})}", flush=True)
    for n, c in tables(h)[:3]:
        print(f"   表 {n}行: " + " / ".join("|".join(r) for r in c))
    if not tables(h):
        # 表でない作り：dl/li/div の繰り返しの数だけ
        print(f"   表なし dl{h.count('<dl')} li{h.count('<li')} 艇番らしき数字の並び{len(re.findall(r'[1-6]号艇', t))}")
    links = []
    for href in re.findall(r'href\s*=\s*["\']([^"\'#]+)["\']', h):
        v = up.urljoin(u, href)
        if up.urlparse(v).netloc == up.urlparse(base).netloc and re.search(r"(timerank|comment|zenken|day=|hiduke|date=|kaisai)", v, re.I): links.append(v)
    links = list(dict.fromkeys(links))
    if links: print("   リンク:", " | ".join(links[:15]))
only = ([int(x) for x in sys.argv[1:]] or [j for j in SITES if j not in EXCLUDE]) if __name__ == "__main__" else []
for j in only:
    if j in EXCLUDE: continue
    base = SITES[j]; print(f"\n######## {j:02d} {base}", flush=True)
    code, top = get(base + "/")
    cand = []
    for href, lab in re.findall(r'<a[^>]+href="([^"#]+)"[^>]*>(.*?)</a>', top, re.S):
        lab = text(lab).strip()[:30]; v = up.urljoin(base + "/", href)
        if up.urlparse(v).netloc == up.urlparse(base).netloc and KEY.search(href + lab): cand.append((v, lab))
    for p, lab in (("timerank", "前検（推測）"), ("racers_comment", "コメント（推測）")):
        cand.append((base + f"/modules/raceinfo/?page=index_{p}", lab))
    seen = set(); n = 0
    print("トップ", code, "候補:", " | ".join(f"{l}={v}" for v, l in cand[:12]))
    for v, lab in cand:
        if v in seen or n >= 4: continue
        seen.add(v); n += 1; show(base, v, lab)
