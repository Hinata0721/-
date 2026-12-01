import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""JMA tide predictions (気象庁 潮位表, https://www.data.jma.go.jp/kaiyou/db/tide/suisan/) for venues on the sea.
Format per line: 24 hourly heights (3 chars each, cm, cols 1-72), YYMMDD (73-78), station code (79-80), ..."""
import os, subprocess, sys
import pandas as pd
# 公式の場データで「干満差あり」の場だけ（大村は近い観測点がないため対象外）
STATION = {3: "TK", 4: "TK", 6: "MI", 14: "KM", 15: "TX", 16: "UN", 17: "Q8", 18: "QA", 19: "MO", 20: "N0", 22: "QF"}
NAMES = {"TK": "東京", "MI": "舞阪", "G5": "形原", "ZD": "鬼崎", "G3": "四日市港", "ZG": "三国", "OS": "大阪", "AM": "尼崎",
         "KM": "小松島", "TX": "多度津", "UN": "宇野", "Q8": "広島", "QA": "徳山", "MO": "門司", "N0": "砂津", "QF": "博多", "KA": "唐津"}
D = ROOT + "/raw/tide"

def download(years):
    for y in years:
        for st in sorted(set(STATION.values())):
            fn = f"{D}/{y}_{st}.txt"
            if os.path.exists(fn) and os.path.getsize(fn) > 1000: continue
            subprocess.run(["curl", "-s", "-f", "-m", "60", "-o", fn, f"https://www.data.jma.go.jp/kaiyou/data/db/tide/suisan/txt/{y}/{st}.txt"])

def load():
    rows = []
    for f in sorted(os.listdir(D)):
        st = f[5:7]
        for line in open(f"{D}/{f}", encoding="ascii", errors="replace"):
            if len(line) < 80: continue
            try:
                h = [int(line[i * 3:i * 3 + 3]) for i in range(24)]
                ymd = line[72:78].replace(" ", "0")
                date = pd.Timestamp(f"20{ymd[:2]}-{ymd[2:4]}-{ymd[4:6]}")
            except ValueError:
                continue
            rows.append((st, date, h))
    return {(st, d): h for st, d, h in rows}

def tide_at(table, jcd, date, hhmm):
    st = STATION.get(int(jcd))
    if st is None: return (None, None)
    h = table.get((st, pd.Timestamp(date)))
    if h is None: return (None, None)
    hh, mm = map(int, hhmm.split(":")); t = hh + mm / 60
    i = min(int(t), 22); f = t - i
    lvl = h[i] + (h[i + 1] - h[i]) * f
    mean = sum(h) / 24
    return (lvl - mean, h[i + 1] - h[i])

if __name__ == "__main__":
    download(range(int(sys.argv[1]), int(sys.argv[2]) + 1))
    print(len(os.listdir(D)))
