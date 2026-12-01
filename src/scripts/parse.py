import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""Parse official mbrace K (results) and B (program) LZH files into CSVs."""
import glob, os, re, sys, unicodedata
import lhafile
import pandas as pd

RAW = ROOT + "/raw"
OUT = ROOT + "/work"

def z2h(s):
    return unicodedata.normalize("NFKC", s)

def read_lzh(path):
    lf = lhafile.Lhafile(path)
    for n in lf.namelist():
        return lf.read(n).decode("cp932", errors="replace")
    return ""

RACE_HDR_K = re.compile(r"^\s+(\d{1,2})R\s+(.*?)\s+H(\d+)m\s+(\S+)\s+風\s+(\S+)\s+(\d+)m\s+波\s+(\d+)cm")

def parse_k(path):
    txt = read_lzh(path)
    d = os.path.basename(path)[1:7]
    date = f"20{d[:2]}-{d[2:4]}-{d[4:6]}"
    races, boats = [], []
    jcd = None
    cur = None
    for line in txt.splitlines():
        m = re.match(r"^(\d\d)KBGN", line)
        if m:
            jcd = int(m.group(1)); cur = None; continue
        if jcd is None:
            continue
        m = RACE_HDR_K.match(line)
        if m:
            cur = dict(date=date, jcd=jcd, rno=int(m.group(1)), race_name=z2h(m.group(2)).strip(),
                       weather=m.group(4).replace("　", ""), wind_dir=m.group(5).replace("　", ""),
                       wind=int(m.group(6)), wave=int(m.group(7)),
                       tri=None, tri_pay=None, tri_pop=None, trio=None, trio_pay=None,
                       exa=None, exa_pay=None, kimarite=None, tan=None, tan_pay=None, qui=None, qui_pay=None)
            races.append(cur); continue
        if cur is None:
            continue
        t = line.strip()
        if "ﾚｰｽﾀｲﾑ" in line or "レースタイム" in z2h(line):
            cur["kimarite"] = z2h(t.split()[-1]).strip() if t.split() else None
            continue
        parts = re.split(r" +", t)
        if len(parts) >= 9 and re.fullmatch(r"(0[1-6]|[FLKSL]\d?|\S\S)", parts[0]) and re.fullmatch(r"[1-6]", parts[1]) and re.fullmatch(r"\d{4}", parts[2]):
            def num(x):
                try: return float(x)
                except: return None
            fin = parts[0]
            boats.append(dict(date=date, jcd=jcd, rno=cur["rno"], finish=int(fin) if fin.isdigit() else None,
                              finish_raw=fin, lane=int(parts[1]), toban=int(parts[2]),
                              motor_no=num(parts[4]), boat_no=num(parts[5]), ex_time=num(parts[6]),
                              course=int(parts[7]) if parts[7].isdigit() else None,
                              st_race=num(parts[8]) if len(parts) > 8 else None))
            continue
        z = z2h(t)
        m = re.match(r"^3連単\s+(\d-\d-\d)\s+(\d+)\s+人気\s+(\d+)", z)
        if m and cur["tri"] is None:
            cur["tri"], cur["tri_pay"], cur["tri_pop"] = m.group(1), int(m.group(2)), int(m.group(3)); continue
        m = re.match(r"^3連複\s+(\d-\d-\d)\s+(\d+)", z)
        if m and cur["trio"] is None:
            cur["trio"], cur["trio_pay"] = m.group(1), int(m.group(2)); continue
        m = re.match(r"^単勝\s+(\d)\s+(\d+)", z)
        if m and cur["tan"] is None:
            cur["tan"], cur["tan_pay"] = m.group(1), int(m.group(2)); continue
        m = re.match(r"^2連複\s+(\d-\d)\s+(\d+)", z)
        if m and cur["qui"] is None:
            cur["qui"], cur["qui_pay"] = m.group(1), int(m.group(2)); continue
        m = re.match(r"^2連単\s+(\d-\d)\s+(\d+)", z)
        if m and cur["exa"] is None:
            cur["exa"], cur["exa_pay"] = m.group(1), int(m.group(2)); continue
    return races, boats

ROW_B = re.compile(r"^([1-6]) (\d{4})(.{4})(\d{2})(.{2})(\d{2})([AB][12])(.*)$")
WIDTHS = [5, 6, 5, 6, 3, 6, 3, 6]

def parse_b(path):
    txt = read_lzh(path)
    d = os.path.basename(path)[1:7]
    date = f"20{d[:2]}-{d[2:4]}-{d[4:6]}"
    rows, races = [], []
    jcd = None; rno = None; grade_title = ""
    for line in txt.splitlines():
        m = re.match(r"^(\d\d)BBGN", line)
        if m:
            jcd = int(m.group(1)); rno = None; grade_title = ""; continue
        if jcd is None:
            continue
        z = z2h(line)
        if rno is None and not grade_title and "ボートレース" in z and "第" in z:
            grade_title = z.strip()
        m = re.match(r"^\s*(\d{1,2})R\s+(.*?)\s+H(\d+)m\s+電話投票締切予定(\d+:\d+)", z)
        if m:
            rno = int(m.group(1))
            races.append(dict(date=date, jcd=jcd, rno=rno, b_race_name=m.group(2).strip(),
                              deadline=m.group(4), title=grade_title))
            continue
        if rno is None:
            continue
        m = ROW_B.match(line)
        if m:
            g = list(m.groups()[:7])
            tail = m.group(8)
            pos = 0; vals = []
            try:
                for w in WIDTHS:
                    vals.append(float(tail[pos:pos + w])); pos += w
            except ValueError:
                continue
            g += [None] + vals
            rest = tail[pos:]
            rows.append(dict(date=date, jcd=jcd, rno=rno, lane=int(g[0]), toban=int(g[1]),
                             name=g[2].replace("　", ""), age=int(g[3]), branch=g[4].replace("　", ""),
                             weight=int(g[5]), cls=g[6], nat_win=g[8], nat_2=g[9],
                             loc_win=g[10], loc_2=g[11], motor=int(g[12]), motor_2=g[13],
                             boat=int(g[14]), boat_2=g[15], series=rest[:13].rstrip() if rest else ""))
    return races, rows

if __name__ == "__main__":
    kr, kb, br, bb = [], [], [], []
    for p in sorted(glob.glob(f"{RAW}/K/*.lzh")):
        try:
            r, b = parse_k(p); kr += r; kb += b
        except Exception as e:
            print("K fail", p, e)
    for p in sorted(glob.glob(f"{RAW}/B/*.lzh")):
        try:
            r, b = parse_b(p); br += r; bb += b
        except Exception as e:
            print("B fail", p, e)
    pd.DataFrame(kr).to_parquet(f"{OUT}/k_races.parquet")
    pd.DataFrame(kb).to_parquet(f"{OUT}/k_boats.parquet")
    pd.DataFrame(br).to_parquet(f"{OUT}/b_races.parquet")
    pd.DataFrame(bb).to_parquet(f"{OUT}/b_boats.parquet")
    print(len(kr), len(kb), len(br), len(bb))
