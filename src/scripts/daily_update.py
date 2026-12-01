"""毎日の差分取得：直近14日分で手元にない番組表（B）・競走成績（K）、今年と来年の潮位表、場データ（水質・干満差）を取る。
raw/ に足すだけ（既存ファイルは触らない）。work/*.parquet は parse.py で作り直す（数十秒）。"""
import datetime as dt, json, os, subprocess, sys
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
JST = dt.timezone(dt.timedelta(hours=9))

def get(url, out):
    if os.path.exists(out) and os.path.getsize(out) > 0: return "skip"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    r = subprocess.run(["curl", "-s", "-f", "-m", "60", "-o", out, url])
    if r.returncode != 0 and os.path.exists(out): os.remove(out)
    return "ok" if r.returncode == 0 else "fail"

def main():
    today = dt.datetime.now(JST).date()
    res = {}
    for i in range(14, -1, -1):
        d = today - dt.timedelta(days=i)
        res[f"B{d:%y%m%d}"] = get(f"https://www1.mbrace.or.jp/od2/B/{d:%Y%m}/b{d:%y%m%d}.lzh", f"{ROOT}/raw/B/b{d:%y%m%d}.lzh")
        if d < today:  # 競走成績は日が終わってから（途中のファイルを保存しない）
            res[f"K{d:%y%m%d}"] = get(f"https://www1.mbrace.or.jp/od2/K/{d:%Y%m}/k{d:%y%m%d}.lzh", f"{ROOT}/raw/K/k{d:%y%m%d}.lzh")
    import tide
    tide.D = f"{ROOT}/raw/tide"; os.makedirs(tide.D, exist_ok=True)
    tide.download([today.year] + ([today.year + 1] if today.month == 12 else []))  # 来年分は12月だけ試す
    vs = f"{ROOT}/work/venue_static.json"
    import time
    if not os.path.exists(vs) or time.time() - os.path.getmtime(vs) > 30 * 86400:  # 30日に1回だけ取り直す
        subprocess.run([sys.executable, f"{ROOT}/src/scripts/venue_static.py"])
    print(json.dumps({k: v for k, v in res.items() if v != "skip"}))

if __name__ == "__main__":
    main()
