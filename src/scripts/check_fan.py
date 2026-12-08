"""（2026-12-08）公式のダウンロードページにある「レーサー期別成績（ファン手帳）」の場所と形を確かめる。
1件ずつ、間は3秒以上。読み取った内容の先頭だけを表示する。"""
import re, subprocess, sys, time, tempfile, os

def get(url, path=None):
    time.sleep(3)
    args = ["curl", "-sS", "-L", "--max-time", "60", "-w", "\n%{http_code}", url]
    if path:
        args = ["curl", "-sS", "-L", "--max-time", "60", "-o", path, "-w", "%{http_code}", url]
    out = subprocess.run(args, capture_output=True)
    return out.stdout

pages = ["https://www.boatrace.jp/owpc/pc/extra/data/download.html",
         "https://www.boatrace.jp/owpc/pc/extra/data/layout.html"]
for u in pages:
    raw = get(u)
    txt = raw.decode("utf-8", "replace")
    print("=====", u, "status", txt[-3:])
    links = sorted(set(re.findall(r'href="([^"]*(?:fan|kibetsu|layout)[^"]*)"', txt)))
    print("links:", links[:60])
    body = re.sub(r"<script.*?</script>|<style.*?</style>", "", txt, flags=re.S)
    body = re.sub(r"<[^>]+>", " ", body)
    body = re.sub(r"\s+", " ", body)
    i = body.find("期別")
    print("text:", body[max(0, i - 200):i + 6000] if i >= 0 else body[:1500])

name = sys.argv[1] if len(sys.argv) > 1 else "fan2504"
for base in ["https://www.boatrace.jp/static_extra/pc_static/download/data/kibetsu/"]:
    d = tempfile.mkdtemp(); p = os.path.join(d, name + ".lzh")
    st = get(base + name + ".lzh", p)
    print("=====", base + name + ".lzh", "status", st, "size", os.path.getsize(p) if os.path.exists(p) else -1)
    try:
        import lhafile
        f = lhafile.Lhafile(p); n = f.namelist()[0]; data = f.read(n).decode("cp932", "replace")
        lines = data.splitlines()
        print("file", n, "lines", len(lines), "line length", len(lines[0].encode("cp932", "replace")))
        for l in lines[:2]:
            print(repr(l))
    except Exception as e:
        print("read error", e)
