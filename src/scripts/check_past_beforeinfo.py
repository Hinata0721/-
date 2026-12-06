"""過去の直前情報ページに、展示進入・展示ST・チルト・部品交換が今も残っているかを数件だけ確かめる（2026-12-06、手で動かす）。
公式ページの中身はコミットしない。読み取れた項目の有無と件数だけを出す。アクセスは scrape_official の間隔（3秒以上・1件ずつ）。"""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("FETCH_TRIES", "1")
from scrape_official import fetch, parse_beforeinfo
for a in sys.argv[1:]:
    hd, j, r = a.split(":")
    h = fetch("beforeinfo", hd, int(j), int(r))
    if not h:
        print(a, "取得できず"); continue
    b = parse_beforeinfo(h); boats = b.get("boats") or {}; st = b.get("st") or {}
    print(a, json.dumps(dict(
        boats=len(boats),
        ex_time=sum(1 for v in boats.values() if v.get("ex_time")),
        tilt=sum(1 for v in boats.values() if v.get("tilt") is not None),
        parts_any=sum(1 for v in boats.values() if v.get("parts")),
        st_entries=len(st),
        st_values=sum(1 for v in st.values() if v.get("st") is not None),
        course_differs=sum(1 for l, v in st.items() if str(v.get("course")) != str(l)),
        weather=sorted((b.get("weather") or {}).keys())), ensure_ascii=False))
