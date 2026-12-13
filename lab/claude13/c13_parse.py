"""公式の競走成績(K)・番組表(B)と、直前情報（BoatraceOpenAPI previews v3）を表にする。
出力は環境変数 C13_DATA のフォルダ（本番の work/ には書かない）。"""
import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
ROOT = os.environ.get("YOSO_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import parse  # 本番の読み取り関数をそのまま使う（書き込みはしない）
OUT = os.environ["C13_DATA"]
PREV = os.environ.get("C13_PREVIEWS", "/home/user/boatraceopenapi/previews/docs/v3")

def _k(p):
    try: return parse.parse_k(p)
    except Exception as e: print("K fail", p, e); return [], []
def _b(p):
    try: return parse.parse_b(p)
    except Exception as e: print("B fail", p, e); return [], []

def _pv(p):
    rr, bb = [], []
    for r in json.load(open(p)).get("previews", []):
        if r.get("wind_speed") is None and r.get("date") is None: continue
        key = dict(date=r["date"], jcd=r["stadium_number"], rno=r["number"])
        rr.append(dict(key, pv_wind=r.get("wind_speed"), pv_wdir=r.get("wind_direction_number"), pv_wave=r.get("wave_height"),
                       pv_weather=r.get("weather_number"), pv_air=r.get("air_temperature"), pv_water=r.get("water_temperature")))
        for b in r.get("boats") or []:
            if not b.get("racer_boat_number"): continue
            bb.append(dict(key, lane=b["racer_boat_number"], x_course=b.get("racer_course_number"), x_st=b.get("racer_start_timing"),
                           x_weight=b.get("racer_weight"), x_wadj=b.get("racer_weight_adjustment"),
                           x_time=b.get("racer_exhibition_time"), x_tilt=b.get("racer_tilt_adjustment")))
    return rr, bb

def run(fn, files, name_r, name_b, workers=4):
    R, B = [], []
    with ProcessPoolExecutor(workers) as ex:
        for r, b in ex.map(fn, files, chunksize=8):
            R += r; B += b
    pd.DataFrame(R).to_parquet(f"{OUT}/{name_r}.parquet"); pd.DataFrame(B).to_parquet(f"{OUT}/{name_b}.parquet")
    print(name_r, len(R), name_b, len(B), flush=True)

if __name__ == "__main__":
    run(_k, sorted(glob.glob(f"{ROOT}/raw/K/*.lzh")), "k_races", "k_boats")
    run(_b, sorted(glob.glob(f"{ROOT}/raw/B/*.lzh")), "b_races", "b_boats")
    pf = sorted(p for y in range(2021, 2027) for p in glob.glob(f"{PREV}/{y}/*.json"))
    run(_pv, pf, "pv_races", "pv_boats")
