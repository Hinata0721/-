"""調査用：直前情報ページの取得と解析結果を表示する（本番の処理には使わない）。
使い方: python3 src/scripts/diag_beforeinfo.py 20261202 11 1 [11 11 ...]  （日付 場 R の組を並べる）"""
import sys, re
from bs4 import BeautifulSoup
from scrape_official import fetch, parse_beforeinfo
hd = sys.argv[1]; args = sys.argv[2:]
for jcd, rno in zip(args[0::2], args[1::2]):
    jcd, rno = int(jcd), int(rno)
    html = fetch("beforeinfo", hd, jcd, rno, use_cache=False)
    print(f"== {hd} jcd={jcd} R{rno} html={'None' if html is None else len(html)}")
    if not html: continue
    info = parse_beforeinfo(html)
    print(" ex_time:", {l: b.get("ex_time") for l, b in info["boats"].items()})
    print(" st:", {l: v.get("raw") for l, v in info["st"].items()}, "weather:", info["weather"])
    s = BeautifulSoup(html, "lxml")
    print(" tables is-w748:", len(s.select("table.is-w748 tbody")), " any table classes:", sorted({" ".join(t.get("class", [])) for t in s.select("table")})[:8])
    for tb in s.select("table.is-w748 tbody")[:2]:
        print(" row cells:", [td.get_text(" ", strip=True)[:20] for td in tb.select("td")][:10])
    t = s.get_text(" ", strip=True)
    for kw in ("欠場", "中止", "展示", "データはありません", "準備中"):
        i = t.find(kw)
        if i >= 0: print(f" text near {kw}:", t[max(0, i - 60):i + 60])
