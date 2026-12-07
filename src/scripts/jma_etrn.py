"""気象庁「過去の気象データ検索」（https://www.data.jma.go.jp/stats/etrn/）の日別値（気象台・特別地域気象観測所）を月ごとに取る（2026-12-07〜、分析用。予想・表示は変えない）。
出典：気象庁ホームページ（加工して利用：表の数値だけを取り出して保存）。1回ずつ・間は3.5秒以上・curlの既定のまま。200以外ならその場で止める。
使い方：python3 jma_etrn.py probe | python3 jma_etrn.py fetch 2024-07 2026-11 OUTCSV"""
import io, re, subprocess, sys, time
import pandas as pd
# 場（jcd）→ 近い気象台など（府県番号, 地点番号, 名前）
STATION = {"前橋": (42, 47624), "東京": (44, 47662), "浜松": (50, 47654), "名古屋": (51, 47636), "津": (53, 47651), "福井": (57, 47616),
           "京都": (61, 47759), "大阪": (62, 47772), "徳島": (71, 47895), "多度津": (72, 47890), "岡山": (66, 47768), "広島": (67, 47765),
           "山口": (81, 47784), "下関": (81, 47762), "福岡": (82, 47807), "佐賀": (85, 47813), "長崎": (84, 47817)}
VENUE = {1: "前橋", 2: "東京", 3: "東京", 4: "東京", 5: "東京", 6: "浜松", 7: "名古屋", 8: "名古屋", 9: "津", 10: "福井", 11: "京都", 12: "大阪",
         13: "大阪", 14: "徳島", 15: "多度津", 16: "岡山", 17: "広島", 18: "山口", 19: "下関", 20: "下関", 21: "下関", 22: "福岡", 23: "佐賀", 24: "長崎"}
COLS = ["day", "p_local", "p_sea", "rain_sum", "rain_1h", "rain_10m", "t_mean", "t_max", "t_min", "rh_mean", "rh_min",
        "w_mean", "w_max", "w_max_dir", "gust", "gust_dir", "sun", "snow_fall", "snow_depth", "wx_day", "wx_night"]
LAST = [0.0]

def get(prec, block, y, m):
    gap = time.time() - LAST[0]
    if gap < 3.5: time.sleep(3.5 - gap)
    url = f"https://www.data.jma.go.jp/stats/etrn/view/daily_s1.php?prec_no={prec}&block_no={block}&year={y}&month={m}&day=&view="
    r = subprocess.run(["curl", "-s", "-m", "60", "-w", "\n%{http_code}", url], capture_output=True); LAST[0] = time.time()
    body, _, code = r.stdout.rpartition(b"\n"); code = code.decode().strip()
    if code != "200": print("STOP http", code, url, flush=True); sys.exit(3)
    return body.decode("utf-8", "ignore")

def num(v):
    s = re.sub(r"[\)\]\s×#/]", "", str(v)).replace("--", "")
    try: return float(s)
    except ValueError: return None

def parse(html, name, y, m):
    title = re.search(r"<h3[^>]*>(.*?)</h3>", html, re.S); title = re.sub(r"<[^>]+>", "", title.group(1)) if title else ""
    if name not in title: print("WARN title", name, title[:80], flush=True)
    t = re.search(r'<table[^>]*id="tablefix1"[^>]*>(.*?)</table>', html, re.S)
    rows = re.findall(r'<tr class="mtx"[^>]*>(.*?)</tr>', t.group(1), re.S) if t else []
    out = []
    for tr in rows:
        tds = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        if not tds or not tds[0].isdigit(): continue
        rec = dict(station=name, date=f"{y}-{m:02d}-{int(tds[0]):02d}")
        for k, v in zip(COLS[1:], tds[1:]):
            rec[k] = v if k.endswith("_dir") or k.startswith("wx_") else num(v)
        out.append(rec)
    return title, out

if __name__ == "__main__":
    if sys.argv[1] == "probe":
        h = get(44, 47662, 2025, 6); ti, rows = parse(h, "東京", 2025, 6); print("TITLE", ti); print(pd.DataFrame(rows).head(5).to_string())
        print("TABLES", re.findall(r"<table[^>]*>", h)[:8]); i = h.find("<table"); j = h.find("id=\"tablefix1\"")
        print("TRS", re.findall(r"<tr[^>]*>", h)[:12]); k = h.find(">1<", j if j > 0 else 0); print("ROW1", h[k-300:k+700].replace("\n", " "))
        sys.exit(0)
    a, b, outp = sys.argv[2], sys.argv[3], sys.argv[4]
    months = pd.period_range(a, b, freq="M"); allr = []
    for name, (prec, block) in STATION.items():
        for p in months:
            ti, rows = parse(get(prec, block, p.year, p.month), name, p.year, p.month)
            if not rows: print("WARN empty", name, p, flush=True)
            allr += rows
        print("done", name, len(allr), flush=True)
    df = pd.DataFrame(allr).drop(columns=["wx_day", "wx_night"], errors="ignore")
    df.to_csv(outp, index=False); print("saved", outp, df.shape)
