import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""Fetch boatrace.jp 直前情報 (beforeinfo) and 3連単 odds pages; parse to dicts."""
import json, os, re, subprocess, sys, time, warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

CACHE = ROOT + "/cache"
os.makedirs(CACHE, exist_ok=True)

# 公式ページの取得（2026-12-02 見直し）：失敗・時間切れ・中身のないページは、待ち時間を延ばしながら取り直す。
# 取れなかった時は None を返し、FETCH_LOG に1件ずつ残す（predict.py がレースごとの記録と1日の件数に使う）。
# 取れないことを「データがない」と扱わない：呼び出し側は None を「取得失敗」として扱い、次の更新で取り直す。
FETCH_TRIES = int(os.environ.get("FETCH_TRIES", "3"))
FETCH_BACKOFF = [float(x) for x in os.environ.get("FETCH_BACKOFF", "2,6").split(",")]
FETCH_TIMEOUT = os.environ.get("FETCH_TIMEOUT", "30")
FETCH_LOG = []   # dict(kind, jcd, rno, ok, tries, reason)
CURL = os.environ.get("FETCH_CURL", "curl")   # 試験で差し替えるため

def page_ok(t):
    """ページとして最後まで読めたか（空・途中で切れた・エラー画面を弾く）。"""
    if not t or len(t) < 3000: return False, "中身が空か短すぎる"
    if "</html>" not in t[-2000:].lower(): return False, "ページの途中で切れている"
    if "heading2_title" not in t and "table" not in t: return False, "レースのページではない"
    return True, ""

def fetch(kind, hd, jcd, rno, use_cache=True):
    fn = f"{CACHE}/{kind}_{hd}_{jcd:02d}_{rno:02d}.html"
    if use_cache and os.path.exists(fn) and os.path.getsize(fn) > 1000:
        return open(fn, encoding="utf-8").read()
    if kind == "pointrank":
        url = f"https://www.boatrace.jp/owpc/pc/race/pointrank?hd={hd}&jcd={jcd:02d}"
    else:
        url = f"https://www.boatrace.jp/owpc/pc/race/{kind}?rno={rno}&jcd={jcd:02d}&hd={hd}"
    t0 = time.time(); reason = ""; t = None
    for i in range(FETCH_TRIES):
        if i: time.sleep(FETCH_BACKOFF[min(i - 1, len(FETCH_BACKOFF) - 1)])
        r = subprocess.run([CURL, "-sS", "-f", "-m", FETCH_TIMEOUT, url], capture_output=True)
        if r.returncode != 0:
            m_ = re.search(r"error: (\d{3})", r.stderr.decode("utf-8", "replace"))
            reason = "時間切れ" if r.returncode == 28 else f"公式サイトがHTTP {m_.group(1)}を返した" if m_ else f"通信エラー（curl {r.returncode}）"
            continue
        t = r.stdout.decode("utf-8", errors="replace")
        ok, why = page_ok(t)
        if ok: break
        reason = why; t = None
    FETCH_LOG.append(dict(kind=kind, jcd=jcd, rno=rno, ok=t is not None, tries=i + 1, reason="" if t is not None else reason))
    if t is None:
        print(f"[fetch-fail] {kind} jcd={jcd} R{rno} {reason}（{i + 1}回試して失敗）", flush=True)
        return None
    if i:
        print(f"[fetch-retry-ok] {kind} jcd={jcd} R{rno} {i + 1}回目で取得（直前の失敗：{reason}）", flush=True)
    if time.time() - t0 > 8:  # 遅いページをログに出す（更新を速くするための調査用）
        print(f"[fetch-slow] {kind} jcd={jcd} R{rno} {time.time() - t0:.0f}s", flush=True)
    if use_cache:
        open(fn, "w", encoding="utf-8").write(t)
    return t

def fnum(s):
    try: return float(s)
    except: return None

def parse_beforeinfo(html):
    s = BeautifulSoup(html, "lxml")
    out = {"boats": {}, "st": {}, "weather": {}}
    for tb in s.select("table.is-w748 tbody"):
        tds = tb.select("td")
        if not tds: continue
        lane_txt = tds[0].get_text(strip=True)
        if not lane_txt.isdigit(): continue
        lane = int(lane_txt)
        cells = [td.get_text(" ", strip=True) for td in tds]
        # columns: 枠, 写真, 名前, 体重, 展示タイム, チルト, プロペラ, 部品交換, 前走成績...
        trs = tb.select("tr")
        prev = {}
        try:
            prev["R"] = [x.get_text(strip=True) for x in trs[0].select("td")[9:]] if len(trs) else []
            prev["course"] = [x.get_text(strip=True) for x in trs[1].select("td")[1:]] if len(trs) > 1 else []
            prev["st"] = [x.get_text(strip=True) for x in trs[2].select("td")[2:]] if len(trs) > 2 else []
            prev["finish"] = [x.get_text(strip=True) for x in trs[3].select("td")[1:]] if len(trs) > 3 else []
        except Exception:
            prev = {}
        out["boats"][lane] = dict(prev=prev, ex_time=fnum(cells[4]) if len(cells) > 4 else None,
                                  tilt=fnum(cells[5]) if len(cells) > 5 else None,
                                  propeller=cells[6] if len(cells) > 6 else "",
                                  parts=cells[7] if len(cells) > 7 else "")
    # start exhibition
    for i, div in enumerate(s.select("div.table1_boatImage1"), start=1):
        num = div.select_one(".table1_boatImage1Number")
        tm = div.select_one(".table1_boatImage1Time")
        if num is None: continue
        lane = int(re.sub(r"\D", "", num.get_text()) or 0)
        t = tm.get_text(strip=True) if tm else ""
        flying = t.startswith("F")
        v = fnum(t.replace("F", "").replace("L", ""))
        out["st"][lane] = dict(course=i, st=(-v if flying and v is not None else v), raw=t)
    w = s.select_one(".weather1")
    if w:
        txt = w.get_text(" ", strip=True)
        m = re.search(r"風速\s*(\d+)m", txt); out["weather"]["wind"] = int(m.group(1)) if m else None
        m = re.search(r"波高\s*(\d+)cm", txt); out["weather"]["wave"] = int(m.group(1)) if m else None
        m = re.search(r"気温\s*([\d.]+)", txt); out["weather"]["temp"] = fnum(m.group(1)) if m else None
        m = re.search(r"水温\s*([\d.]+)", txt); out["weather"]["water"] = fnum(m.group(1)) if m else None
        wd = s.select_one(".weather1_bodyUnit.is-windDirection p")
        out["weather"]["wind_dir_class"] = " ".join(wd.get("class", [])) if wd else None
    return out

def parse_odds3t(html):
    """Returns {'1-2-3': odds, ...} and the label (締切時オッズ / 更新時刻)."""
    s = BeautifulSoup(html, "lxml")
    label = s.select_one(".tab4_time")
    label = label.get_text(" ", strip=True) if label else ""
    tbody = s.select("div.table1 table tbody")
    odds = {}
    for tb in tbody:
        rows = tb.select("tr")
        if not rows: continue
        # Layout: 6 column groups (1st boat = 1..6); each row has 2nd/3rd per group.
        second = [None] * 6
        for tr in rows:
            tds = tr.select("td")
            col = 0; g = 0
            i = 0
            cells = []
            for td in tds:
                cls = td.get("class", [])
                cells.append((cls, td.get_text(strip=True), int(td.get("rowspan", 1))))
            # walk groups
            j = 0
            for g in range(6):
                if j >= len(cells): break
                if cells[j][2] > 1 or (len(cells) == 18 and True):
                    if len(cells) == 18:
                        second[g] = cells[j][1]; j += 1
                third = cells[j][1]; val = cells[j + 1][1]; j += 2
                if second[g] and third.isdigit():
                    odds[f"{g+1}-{second[g]}-{third}"] = fnum(val)
        if odds: break
    return odds, label

if __name__ == "__main__":
    hd, jcd, rno = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    b = parse_beforeinfo(fetch("beforeinfo", hd, jcd, rno))
    print(json.dumps(b, ensure_ascii=False, indent=1))
    o, lab = parse_odds3t(fetch("odds3t", hd, jcd, rno))
    print(lab, len(o), list(o.items())[:8])


def parse_racelist(html):
    """F/L, 平均ST, 全国/当地/モーター/ボートの勝率・2連率・3連率, 今節成績（R・進入・ST・着順）."""
    s = BeautifulSoup(html, "lxml")
    out = {}
    for tb in s.select("div.table1 table tbody.is-fs12"):
        trs = tb.select("tr")
        if not trs: continue
        tds = [td.get_text(" ", strip=True) for td in trs[0].select("td")]
        if not tds or not tds[0].strip():
            continue
        lane = int(re.sub(r"\D", "", tds[0]) or 0)
        if not 1 <= lane <= 6: continue
        d = {}
        m = re.search(r"F(\d+)\s+L(\d+)\s+([\d.\-]+)", tds[3] if len(tds) > 3 else "")
        if m:
            d["F"], d["L"] = int(m.group(1)), int(m.group(2))
            d["avg_st"] = fnum(m.group(3))
        for key, idx in (("nat", 4), ("loc", 5), ("motor", 6), ("boat", 7)):
            nums = re.findall(r"[\d.]+", tds[idx]) if len(tds) > idx else []
            if key in ("motor", "boat") and len(nums) >= 3:
                d[key] = dict(no=nums[0], r2=fnum(nums[1]), r3=fnum(nums[2]))
            elif len(nums) >= 3:
                d[key] = dict(win=fnum(nums[0]), r2=fnum(nums[1]), r3=fnum(nums[2]))
        rows = [[td.get_text(strip=True) for td in tr.select("td")] for tr in trs]
        d["series_raw"] = rows
        out[lane] = d
    return out

def parse_odds_simple(html):
    """Odds pages other than 3連単: all odds cells in page order, with the section titles."""
    s = BeautifulSoup(html, "lxml")
    vals = [t.get_text(strip=True) for t in s.select("td.oddsPoint")]
    titles = [x.get_text(" ", strip=True) for x in s.select(".title7_mainLabel")]
    return dict(titles=titles, values=vals, n=len(vals))


def parse_pointrank(html):
    """{toban: 得点率} if the page has the table, else {}."""
    s = BeautifulSoup(html, "lxml")
    out = {}
    for tb in s.select("table"):
        heads = [th.get_text(" ", strip=True) for th in tb.select("thead th")]
        if not any("得点率" in h for h in heads): continue
        for tr in tb.select("tbody tr"):
            c = [td.get_text(" ", strip=True) for td in tr.select("td")]
            if len(c) >= 6 and c[1].isdigit():
                out[c[1]] = fnum(c[5])
    return out
