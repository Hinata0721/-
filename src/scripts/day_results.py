import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""その日のうちの結果（2026-12-03）。

公式の競走成績（K ファイル）は1日分がまとまってから（翌日）しか出ないため、それまで履歴が「結果待ち」のままだった。
予想を記録したレースだけ、締切から少したったら公式の結果ページ（raceresult）を1回ずつ見て、着順と3連単の払戻を
work/day_results/YYYY-MM-DD.json に残す。reconcile.py は K ファイルがない日だけこれを使う（K ファイルが出たらそちらが優先）。

- 公式サイトへの負担：取得は scrape_official.fetch（3秒以上あけて1件ずつ・断られたらやめる）。1回の更新で最大 MAX_FETCH 件。
  結果が取れたレースはもう見ない。まだ出ていないレースは RETRY_MIN 分あけて見直し、MAX_TRIES 回で諦める（翌日の K ファイルで埋まる）。
- 予想がブロックされている回（work/fetch_blocked がある）は取りに行かない。
"""
import datetime as dt, json, os, re, sys
sys.path.insert(0, ROOT + "/src/scripts")

W = ROOT + "/work"
D = f"{W}/day_results"
JST = dt.timezone(dt.timedelta(hours=9))
AFTER_MIN = 8       # 締切から何分たったら見に行くか
RETRY_MIN = 10      # 結果がまだの時、次に見るまでの間
MAX_TRIES = 8
MAX_FETCH = int(os.environ.get("DAY_RESULTS_MAX", "40"))

def parse_raceresult(html):
    """結果ページから 3連単の着順・払戻・人気を取り出す。まだ結果がない・中止などで3連単がない時は None。"""
    i = html.find(">3連単<")
    if i < 0: return None
    j = html.find("</tr>", i)
    seg = html[i:j if j > 0 else i + 3000]
    nums = re.findall(r'numberSet1_number[^"]*">\s*([1-6])\s*<', seg)
    pay = re.search(r'is-payout1">\s*&yen;\s*([\d,]+)', seg)
    if len(nums) != 3 or not pay: return None
    pop = re.findall(r"<td>\s*(\d+)\s*</td>", seg[pay.end():])
    return dict(tri="-".join(nums), tri_pay=int(pay.group(1).replace(",", "")), tri_pop=int(pop[0]) if pop else None)

def load(day):
    fn = f"{D}/{day}.json"
    try: return json.load(open(fn, encoding="utf-8"))
    except Exception: return {}

def save(day, m):
    os.makedirs(D, exist_ok=True)
    fn = f"{D}/{day}.json"; tmp = fn + ".tmp"
    json.dump(m, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    os.replace(tmp, fn)

def update(last, have_k, now=None, fetch=None):
    """last: {(day, jcd, rno): 予想の記録}。have_k: K ファイルがそろっている日の集合。結果ページを見て保存し、取得件数を返す。"""
    if os.path.exists(f"{W}/fetch_blocked"): return 0
    now = now or dt.datetime.now(JST)
    if fetch is None:
        import scrape_official as so
        fetch = lambda hd, jcd, rno: so.fetch("raceresult", hd, jcd, rno, use_cache=False)
    todo = []
    for (day, jcd, rno), d in last.items():
        if day in have_k or not d.get("deadline"): continue
        try:
            hh, mm = (int(x) for x in d["deadline"].split(":"))
            dl = dt.datetime.fromisoformat(day).replace(hour=hh, minute=mm, tzinfo=JST)
        except Exception: continue
        if now < dl + dt.timedelta(minutes=AFTER_MIN): continue
        todo.append((dl, day, jcd, rno))
    todo.sort()
    books = {}; n = 0
    for dl, day, jcd, rno in todo:
        if n >= MAX_FETCH: break
        m = books.setdefault(day, load(day)); key = f"{jcd}-{rno}"; e = m.get(key) or {}
        if e.get("tri") or e.get("tries", 0) >= MAX_TRIES: continue
        if e.get("last") and now < dt.datetime.fromisoformat(e["last"]) + dt.timedelta(minutes=RETRY_MIN): continue
        html = fetch(day.replace("-", ""), jcd, rno); n += 1
        r = parse_raceresult(html) if html else None
        if r:  # チケットで見せる、全部の賭け式の払戻（表示だけ。読めなくても3連単の結果はそのまま残す。2027-01-01）
            try:
                import payouts
                p = payouts.from_html(html)
                if p: r["pays"] = p
            except Exception as e: print("WARN day_results pays", repr(e)[:160])
        if r: m[key] = dict(r, at=now.isoformat(timespec="seconds"))
        else: m[key] = dict(tries=e.get("tries", 0) + 1, last=now.isoformat(timespec="seconds"), fetched=bool(html))
    for day, m in books.items(): save(day, m)
    if n: print(f"day_results: 結果ページを {n} 件見た", flush=True)
    return n

def results(day):
    """reconcile.py 用：{(jcd, rno): dict(tri, tri_pay, tri_pop)}。結果が取れたレースだけ。"""
    out = {}
    for k, v in load(day).items():
        if v.get("tri"):
            j, r = (int(x) for x in k.split("-")); out[(j, r)] = v
    return out
