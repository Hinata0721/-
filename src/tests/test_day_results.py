"""当日の結果（day_results.py）の試験：公式の結果ページの読み取りと、見に行く・行かないの判断。"""
import datetime as dt, os, sys, tempfile
os.environ["YOSO_ROOT"] = tempfile.mkdtemp()
os.makedirs(os.environ["YOSO_ROOT"] + "/work", exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + "/../scripts")
import day_results as d

html = open(HERE + "/fixtures/raceresult_sample.html", encoding="utf-8").read()
assert d.parse_raceresult(html) == dict(tri="4-5-3", tri_pay=3590, tri_pop=15), d.parse_raceresult(html)
assert d.parse_raceresult("<html></html>") is None
last = {("2026-12-03", 2, 1): dict(deadline="10:45"), ("2026-12-03", 2, 2): dict(deadline="13:05"),
        ("2026-12-02", 5, 1): dict(deadline="10:00")}
calls = []
def f(hd, j, r): calls.append((hd, j, r)); return html
now = dt.datetime(2026, 12, 3, 13, 10, tzinfo=d.JST)
assert d.update(last, {"2026-12-02"}, now=now, fetch=f) == 1      # 締切8分前のレースと K ファイルのある日は見ない
assert calls == [("20261203", 2, 1)]
PAYS = {"t": [["4", 150]], "f": [["4", 560], ["5", 430]], "e": [["4-5", 510]], "q": [["4-5", 360]], "w": [["4-5", 120], ["3-4", 670], ["3-5", 340]], "3": [["4-5-3", 3590]], "b": [["3-4-5", 1330]]}
assert d.results("2026-12-03") == {(2, 1): dict(tri="4-5-3", tri_pay=3590, tri_pop=15, pays=PAYS, at=now.isoformat(timespec="seconds"))}, d.results("2026-12-03")
assert d.update(last, {"2026-12-02"}, now=now, fetch=f) == 0      # 取れたレースはもう見ない
print("ok")
