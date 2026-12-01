import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""Today's BOATCAST live feeds per venue (YouTube video IDs), from BOATCAST's own schedule data.

Source: https://boatcast.jp/assets/data/live.json (the data behind https://boatcast.jp/live/index.html).
For each venue's all-day feed (title "<場名>... 1〜12R", live_time today) we open its /live/<id>.html page and
take the ID from youtube.com/embed/<ID>. IDs change per meeting day, so this runs on every refresh.
"""
import datetime as dt, json, re, subprocess
from concurrent.futures import ThreadPoolExecutor
W = ROOT + "/work"
JST = dt.timezone(dt.timedelta(hours=9))
VEN = ['桐生','戸田','江戸川','平和島','多摩川','浜名湖','蒲郡','常滑','津','三国','びわこ','住之江','尼崎','鳴門','丸亀','児島','宮島','徳山','下関','若松','芦屋','福岡','唐津','大村']

def get(url):
    r = subprocess.run(["curl", "-s", "-f", "-m", "40", url], capture_output=True)
    return r.stdout.decode("utf-8", errors="replace") if r.returncode == 0 else None

def main():
    now = dt.datetime.now(JST)
    today = now.strftime("%Y-%m-%d")
    out = dict(fetched=now.strftime("%H:%M"), source="https://boatcast.jp/assets/data/live.json", venues={})
    raw = get("https://boatcast.jp/assets/data/live.json")
    out["ok"] = raw is not None
    if raw:
        items = [v for v in json.loads(raw) if str(v.get("live_time", "")).startswith(today)
                 and re.search(r"1[〜～~]12R", v.get("title", ""))]
        def look(v):
            ven = next((x for x in VEN if v["title"].startswith(x)), None)
            if not ven: return None
            url = f"https://boatcast.jp/live/{int(v['id']):06d}.html"
            page = get(url)
            ids = re.findall(r"youtube(?:-nocookie)?\.com/embed/([\w-]{6,})", page or "")
            return ven, dict(page=url, title=v["title"], start=v["live_time"][11:16], youtube_id=ids[0] if ids else None,
                             page_ok=page is not None)
        with ThreadPoolExecutor(8) as ex:
            for r in ex.map(look, items):
                if r: out["venues"][r[0]] = r[1]
    json.dump(out, open(f"{W}/live_video.json", "w"), ensure_ascii=False, indent=1)
    return out

if __name__ == "__main__":
    o = main()
    print(o["fetched"], o["ok"], {v: d["youtube_id"] for v, d in o["venues"].items()})
