"""過去に残らないデータ（展示・締切前オッズの変化など）を毎日ためる。

10分ごとに実行すると、締切前のレースのうち「展示が公開済み」のものについて、
直前情報・出走表・3連単/3連複/2連単2連複/単勝複勝オッズを取り、解析した値を JSON 1行で追記する。
  保存先: snapshots/YYYY/MM/YYYYMMDD.jsonl.gz（1日1ファイル、追記）
  1行の形式: {"at": "HH:MM", "day": "YYYY-MM-DD", "jcd": 場, "rno": R, "deadline": "HH:MM",
             "beforeinfo": {...}, "racelist": {...}, "odds3t": {"1-2-3": 12.3, ...}, "odds_other": {"odds3f": [...], ...}}
HTML を丸ごと保存しないのはリポジトリが大きくなりすぎるため（解析済みの値で1日 数MB 程度）。
将来の学習では、締切何分前の値かを at と deadline の差で選んで使う。
"""
import datetime as dt, gzip, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
import parse
from scrape_official import parse_beforeinfo, parse_racelist, parse_odds3t, parse_odds_simple

JST = dt.timezone(dt.timedelta(hours=9))
NEAR_MIN = int(os.environ.get("SNAP_NEAR_MIN", "35"))

def get(kind, hd, jcd, rno):
    r = subprocess.run(["curl", "-s", "-f", "-m", "60", f"https://www.boatrace.jp/owpc/pc/race/{kind}?rno={rno}&jcd={jcd:02d}&hd={hd}"],
                       capture_output=True)
    return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else None

def main():
    now = dt.datetime.now(JST); day = now.date(); hd = f"{day:%Y%m%d}"
    bfile = f"{ROOT}/raw/B/b{day:%y%m%d}.lzh"
    if not os.path.exists(bfile):
        os.makedirs(os.path.dirname(bfile), exist_ok=True)
        subprocess.run(["curl", "-s", "-f", "-o", bfile, f"https://www1.mbrace.or.jp/od2/B/{day:%Y%m}/b{day:%y%m%d}.lzh"])
    races, _ = parse.parse_b(bfile)
    todo = []
    for r in races:
        h, m = map(int, r["deadline"].split(":"))
        dl = dt.datetime.combine(day, dt.time(h, m), JST)
        # 展示は締切の約15〜25分前に出るので、締切まで35分を超えるレースは見に行かない（取得時間の短縮）
        if now < dl <= now + dt.timedelta(minutes=NEAR_MIN):
            todo.append(r)
    def one(r):
        jcd, rno = r["jcd"], r["rno"]
        bi = get("beforeinfo", hd, jcd, rno)
        b = parse_beforeinfo(bi) if bi else None
        if not b or not all(b["boats"].get(l, {}).get("ex_time") is not None for l in range(1, 7)):
            return None  # 展示前はとらない
        rl = get("racelist", hd, jcd, rno)
        o3 = get("odds3t", hd, jcd, rno)
        rec = dict(at=now.strftime("%H:%M"), day=str(day), jcd=jcd, rno=rno, deadline=r["deadline"],
                   beforeinfo=b, racelist=parse_racelist(rl) if rl else None, odds3t=parse_odds3t(o3)[0] if o3 else None, odds_other={})
        for k in ("odds3f", "odds2tf", "oddstf"):
            h = get(k, hd, jcd, rno); rec["odds_other"][k] = parse_odds_simple(h) if h else None
        return rec
    with ThreadPoolExecutor(8) as ex:
        recs = [x for x in ex.map(one, todo) if x]
    out = f"{ROOT}/snapshots/{day:%Y}/{day:%m}/{hd}.jsonl.gz"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with gzip.open(out, "at", encoding="utf-8") as f:
        for x in recs: f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
    print(now.strftime("%H:%M"), len(recs), "races saved →", out)

if __name__ == "__main__":
    main()
