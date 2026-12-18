"""（2026-12-08）公式の「レーサー期別成績（ファン手帳）」を取り、数値だけを data/fan/fan.csv.gz に保存する。
公式のダウンロードページで配布されているファイル。1件ずつ、間は3秒以上。無いファイルだけ取る。
使い方: python fetch_fan.py [最初のファイル 例 fan2410]
レイアウトは https://www.boatrace.jp/owpc/pc/extra/data/layout.html （2014年後期以降の形）。
fanYY10 は翌年1〜6月、fanYY04 はその年7〜12月に使う（級別の適用期間。算出期間の後に公開）。"""
import csv, gzip, io, os, subprocess, sys, tempfile, time
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data", "fan", "fan.csv.gz")
URL = "https://www.boatrace.jp/static_extra/pc_static/download/data/kibetsu/{}.lzh"

W = [("toban", 4), ("kanji", 16), ("kana", 15), ("shibu", 4), ("cls", 2), ("era", 1), ("birth", 6), ("sex", 1),
     ("age", 2), ("height", 3), ("weight", 2), ("blood", 2), ("win", 4), ("top2", 4), ("n1", 3), ("n2", 3),
     ("nrun", 3), ("yushutsu", 2), ("yusho", 2), ("st", 3)]
for c in range(1, 7):
    W += [(f"c{c}_n", 3), (f"c{c}_top2", 4), (f"c{c}_st", 3), (f"c{c}_sr", 3)]
W += [("cls_p1", 2), ("cls_p2", 2), ("cls_p3", 2), ("ai_prev", 4), ("ai_now", 4), ("year", 4), ("term", 1),
      ("calc_from", 8), ("calc_to", 8), ("yosei", 3)]
SCALE = {"win": 100, "top2": 10, "st": 100, "ai_prev": 100, "ai_now": 100}
for c in range(1, 7):
    SCALE[f"c{c}_top2"] = 10; SCALE[f"c{c}_st"] = 100; SCALE[f"c{c}_sr"] = 100
# 公開リポジトリには名前などを入れず、予想に使う数値だけ残す
KEEP = ["file", "toban", "sex", "age", "weight", "win", "top2", "n1", "n2", "nrun", "yushutsu", "yusho", "st"] + \
       [f"c{c}_{k}" for c in range(1, 7) for k in ("n", "top2", "st", "sr")] + \
       ["cls", "cls_p1", "cls_p2", "cls_p3", "ai_prev", "ai_now", "year", "term", "calc_from", "calc_to"]


def parse(name, text):
    rows = []
    for line in text.splitlines():
        b = line.encode("cp932", "replace")
        if len(b) < 198:
            continue
        o, d = 0, {"file": name}
        for k, w in W:
            d[k] = b[o:o + w].decode("cp932", "replace").strip(); o += w
        if not (d["toban"].isdigit() and d["year"].isdigit() and d["term"] in ("1", "2")):
            continue
        for k, s in SCALE.items():
            d[k] = int(d[k]) / s if d[k].isdigit() else ""
        rows.append({k: d[k] for k in KEEP})
    return rows


def names(first):
    today = date.today()
    out = []
    for y in range(2000 + int(first[3:5]), today.year + 1):
        for mm in ("04", "10"):
            n = f"fan{y % 100:02d}{mm}"
            # 4月分は5月以降、10月分は11月以降でないと出ていない
            if n >= first and (y, int(mm) + 1) <= (today.year, today.month):
                out.append(n)
    return out


def main():
    first = sys.argv[1] if len(sys.argv) > 1 else "fan2410"
    have, rows = set(), []
    if os.path.exists(OUT):
        with gzip.open(OUT, "rt") as f:
            rows = list(csv.DictReader(f))
        have = {r["file"] for r in rows}
    import lhafile
    got = 0
    for n in names(first):
        if n in have:
            continue
        time.sleep(3)
        d = tempfile.mkdtemp(); p = os.path.join(d, n + ".lzh")
        st = subprocess.run(["curl", "-sS", "-L", "--max-time", "90", "-o", p, "-w", "%{http_code}", URL.format(n)],
                            capture_output=True, text=True).stdout
        if st in ("403", "429"):
            print("refused", n, st, "-> stop"); break
        if st != "200":
            print("skip", n, st); continue
        try:
            f = lhafile.Lhafile(p); text = f.read(f.namelist()[0]).decode("cp932", "replace")
        except Exception as e:
            print("unreadable", n, e); continue
        r = parse(n, text); rows += r; got += 1
        print(n, len(r), "rows")
    if got:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=KEEP, lineterminator="\n"); w.writeheader(); w.writerows(rows)
        with gzip.GzipFile(OUT, "wb", mtime=0) as g:
            g.write(buf.getvalue().encode())
    print("files", len({r['file'] for r in rows}), "rows", len(rows), "new files", got)


if __name__ == "__main__":
    main()
