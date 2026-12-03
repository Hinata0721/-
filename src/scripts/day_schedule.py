"""その日の自動更新を何時から始めるかを、当日の公式番組表（B ファイル）の締切時刻から決める（2026-12-03）。

- 番組表にある全会場の1Rのうち、いちばん早い「電話投票締切予定」の START_LEAD 分前（既定45分）を始まりにする。
  予想は締切の35分前（predict.py の NEAR_MIN）から公式ページを取りに行くので、その前に更新の流れを動かしておく。
- 2022-01〜2026-12 の番組表 1,776日分では、1Rの締切がいちばん早いのはモーニングレースの 8:32（三国・鳴門・徳山・芦屋・唐津）、
  最終レースがいちばん遅いのはミッドナイトレースの 22:54（若松）。
- 番組表がまだ取れていない時は、これまででいちばん早い 8:32 に間に合う 7:45 を始まりにする。
- 結果は work/day_schedule.json に残し、GitHub Actions の中では次の回を起動する仕事へ start_epoch として渡す（refresh.yml）。
使い方：python3 src/scripts/day_schedule.py [YYYY-MM-DD]
"""
import datetime as dt, json, os, sys

ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src", "scripts"))
JST = dt.timezone(dt.timedelta(hours=9))
START_LEAD = int(os.environ.get("DAY_START_LEAD", "45"))
FALLBACK = dt.time(7, 45)
VENUES = {1:'桐生',2:'戸田',3:'江戸川',4:'平和島',5:'多摩川',6:'浜名湖',7:'蒲郡',8:'常滑',9:'津',10:'三国',11:'びわこ',12:'住之江',13:'尼崎',14:'鳴門',15:'丸亀',16:'児島',17:'宮島',18:'徳山',19:'下関',20:'若松',21:'芦屋',22:'福岡',23:'唐津',24:'大村'}


def races_of(day):
    fn = os.path.join(ROOT, "raw", "B", f"b{day:%y%m%d}.lzh")
    if not os.path.exists(fn):
        return []
    import parse
    return parse.parse_b(fn)[0]


def schedule(day, races):
    """races: parse_b の races（jcd・rno・deadline "HH:MM"）。返り値：始まりの時刻などの dict。"""
    tm = lambda s: dt.datetime.combine(day, dt.time(*map(int, s.split(":"))), JST)
    ok = [r for r in races if r.get("deadline")]
    if not ok:
        start = dt.datetime.combine(day, FALLBACK, JST)
        return dict(day=str(day), source="番組表なし（いちばん早い8:32に間に合う7:45から）", start=start.strftime("%H:%M"),
                    start_epoch=int(start.timestamp()))
    first = min(ok, key=lambda r: (tm(r["deadline"]), r["jcd"]))
    last = max(ok, key=lambda r: (tm(r["deadline"]), r["jcd"]))
    start = tm(first["deadline"]) - dt.timedelta(minutes=START_LEAD)
    venues = sorted({r["jcd"] for r in ok})
    return dict(day=str(day), source="公式ダウンロード（番組表）",
                first_deadline=first["deadline"], first_race=f"{VENUES.get(first['jcd'], first['jcd'])}{first['rno']}R",
                last_deadline=last["deadline"], last_race=f"{VENUES.get(last['jcd'], last['jcd'])}{last['rno']}R",
                venues=len(venues), lead_min=START_LEAD,
                start=start.strftime("%H:%M"), start_epoch=int(start.timestamp()))


def main():
    day = dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else dt.datetime.now(JST).date()
    try:
        races = races_of(day)
    except Exception as e:
        print("WARN day_schedule: 番組表を読めません", e)
        races = []
    s = schedule(day, races)
    print("day_schedule:", json.dumps(s, ensure_ascii=False))
    os.makedirs(os.path.join(ROOT, "work"), exist_ok=True)
    with open(os.path.join(ROOT, "work", "day_schedule.json"), "w") as f:
        json.dump(s, f, ensure_ascii=False, indent=1)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"start_epoch={s['start_epoch']}\n")


if __name__ == "__main__":
    main()
