"""履歴のチケットで見せる、全部の賭け式の結果と払戻（2027-01-01 ユーザーの希望「全部押せるようにした方が良くない」）。

- 表示だけに使う。予想・判定・成績の数え方には使わない（サイトの予想は3連単だけのまま）
- 新しくページを取りに行かない。前から取っている公式の競走成績（raw/K）と、当日の結果ページ（day_results.py が見たもの）から読む
- 形：{"t":単勝,"f":複勝,"e":2連単,"q":2連複,"w":拡連複,"3":3連単,"b":3連複} の各欄に [[組番, 100円あたりの払戻], …]。
  同着などで複数あれば全部。不成立は []、特払いは [["特払い", 70]]。読めなかった欄は入れない（画面では「データなし」）
"""
import glob, os, re, sys
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, ROOT + "/src/scripts")
KEY = {"単勝": "t", "複勝": "f", "2連単": "e", "2連複": "q", "拡連複": "w", "3連単": "3", "3連複": "b"}
LEN = dict(t=1, f=1, e=2, q=2, w=2, b=3); LEN["3"] = 3
HEAD = re.compile(r"^(単勝|複勝|2連単|2連複|拡連複|3連単|3連複)\s*(.*)$")
PAIR = re.compile(r"(?<!\d)([1-6](?:-[1-6]){0,2})\s+(\d{2,})")

def _items(k, s):
    if "不成立" in s: return []
    m = re.search(r"特払い?\s*(\d+)", s)
    if m: return [["特払い", int(m.group(1))]]
    return [[c, int(p)] for c, p in PAIR.findall(re.sub(r"人気\s*\d+", " ", s)) if c.count("-") + 1 == LEN[k]]

def from_k(path):
    """競走成績ファイル1日分 → {(場, R): 払戻}"""
    import parse
    out = {}; jcd = cur = k = None
    for line in parse.read_lzh(path).splitlines():
        m = re.match(r"^(\d\d)KBGN", line)
        if m: jcd = int(m.group(1)); cur = None; continue
        m = parse.RACE_HDR_K.match(line)
        if m and jcd: cur = out.setdefault((jcd, int(m.group(1))), {}); k = None; continue
        if cur is None: continue
        z = parse.z2h(line).strip(); m = HEAD.match(z)
        if m: k = KEY[m.group(1)]; cur.setdefault(k, []).extend(_items(k, m.group(2)))
        elif k in ("f", "w", "e", "q", "3", "b") and re.match(r"^[1-6](-[1-6])*\s+\d+", z): cur[k].extend(_items(k, z))   # 2行目からの拡連複・同着
        else: k = None
    return {r: v for r, v in out.items() if v}

def from_html(html):
    """公式の結果ページ → 払戻（読めない時は {}）"""
    out = {}
    for name, k in KEY.items():
        i = html.find(">%s<" % name)
        if i < 0: continue
        j = html.find("</tbody>", i); seg = html[i:j if j > 0 else i + 6000]; xs = []
        for row in re.split(r"<tr\b", seg):
            n = re.findall(r'numberSet1_number[^"]*"[^>]*>\s*([1-6])\s*<', row); p = re.search(r'is-payout1">\s*&yen;\s*([\d,]+)', row)
            if p and len(n) == LEN[k]: xs.append(["-".join(n), int(p.group(1).replace(",", ""))])
            elif p and "特払" in row: xs.append(["特払い", int(p.group(1).replace(",", ""))])
        if xs or "不成立" in seg: out[k] = xs
    return out

def day(d):
    """その日の {(場, R): 払戻}。競走成績があればそちら、なければ当日の結果ページから。"""
    fn = f"{ROOT}/raw/K/k{d[2:4]}{d[5:7]}{d[8:10]}.lzh"
    if os.path.exists(fn): return from_k(fn)
    import day_results
    return {k: v["pays"] for k, v in day_results.results(d).items() if v.get("pays")}

def attach(by_day):
    """build_site.py 用：{日付: 行のリスト} の、結果が出ている行に pays を足す。失敗しても公開は止めない（その日はデータなしになるだけ）。"""
    n = 0
    for d, xs in by_day.items():
        try: m = day(d)
        except Exception as e: print("WARN payouts", d, repr(e)[:160]); continue
        for x in xs:
            p = m.get((int(x["jcd"]), int(x["rno"])))
            if p and x.get("result"): x["pays"] = p; n += 1
    return n
