"""気象庁「過去の気象データ・ダウンロード」（https://www.data.jma.go.jp/risk/obsdl/）から時別値を取る（2026-12-07〜、分析用。予想・表示は変えない）。
出典：気象庁ホームページ（加工して利用）。1回ずつ・間は3秒以上・curlの既定のまま。断られた（403/429/5xx）ら止める。
使い方：python3 jma_obsdl.py probe            … 要素の一覧と東京1日分の見本を表示
        python3 jma_obsdl.py fetch OUTDIR      … STATIONS の時別値を年ごとに取って OUTDIR/{station}_{year}.csv.gz（数値だけ）に保存"""
import json, os, re, subprocess, sys, time, urllib.parse, gzip, io
BASE = "https://www.data.jma.go.jp/risk/obsdl"
JAR = "/tmp/obsdl_cookies.txt"
LAST = [0.0]

def call(path, data=None):
    gap = time.time() - LAST[0]
    if gap < 3.5: time.sleep(3.5 - gap)
    cmd = ["curl", "-s", "-m", "120", "-b", JAR, "-c", JAR, "-w", "\n%{http_code}", BASE + path]
    if data is not None: cmd[1:1] = ["--data", urllib.parse.urlencode(data)]
    r = subprocess.run(cmd, capture_output=True); LAST[0] = time.time()
    body, _, code = r.stdout.rpartition(b"\n")
    code = code.decode().strip()
    if code != "200":
        print("STOP http", code, path, flush=True); sys.exit(3)
    return body

def sid():
    t = call("/index.php").decode("utf-8", "ignore")
    m = re.search(r'id="sid"[^>]*value="([^"]+)"', t) or re.search(r'value="([^"]+)"[^>]*id="sid"', t)
    return m.group(1) if m else ""

def table(s, stations, elements, y1, m1, d1, y2, m2, d2):
    data = dict(stationNumList=json.dumps(stations), aggrgPeriod=9, elementNumList=json.dumps([[e, ""] for e in elements]),
                interAnnualFlag=1, ymdList=json.dumps([str(y1), str(y2), str(m1), str(m2), str(d1), str(d2)]), optionNumList="[]",
                downloadFlag="true", rmkFlag=0, disconnectFlag=0, youbiFlag=0, fukenFlag=0, kijiFlag=0, huukouFlag=0, csvFlag=1,
                jikantaiFlag=0, jikantaiList="[1,24]", ymdLiteral=1, PHPSESSID=s)
    return call("/show/table", data).decode("cp932", "ignore")

if __name__ == "__main__":
    if sys.argv[1] == "probe":
        t = call("/index.php").decode("utf-8", "ignore")
        print("INDEX len", len(t)); print("SCRIPTS", re.findall(r'<script[^>]*src="([^"]+)"', t)[:20])
        print("FORMS", re.findall(r'<form[^>]*>', t)[:10]); print("INPUTS", re.findall(r'<input[^>]*>', t)[:20])
        for k in ("sid", "PHPSESSID", "element", "show/table", "ajax", ".php"):
            for m in list(re.finditer(re.escape(k), t))[:3]: print("CTX", k, "|", t[max(0, m.start()-150):m.start()+150].replace("\n", " "))
        print("COOKIES", open(JAR).read()[-400:])
        for path in ("/top/element", "/top/element/", "/top/station"):
            r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-b", JAR, "--data", "aggrgPeriod=9&isTypeNumber=1", BASE + path], capture_output=True); print("TRY", path, r.stdout); time.sleep(4)
        s_ = re.search(r'PHPSESSID\t([^\s]+)', open(JAR).read()); s_ = s_.group(1) if s_ else ""
        t2 = table(s_, ["s47662"], ["201"], 2025, 6, 1, 2025, 6, 1)
        print("=== table 201"); print("\n".join(t2.splitlines()[:12]), flush=True)
