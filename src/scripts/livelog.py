"""本番の記録（work/live_log.jsonl・work/odds_history.jsonl）を日ごとのファイルに分けて持つ（2026-12-06）。
- どちらも毎回追記されて1日 1〜2MB ずつ増え、このままだと GitHub の「1ファイル100MBまで」に来年の夏ごろ届くため
- 今日と昨日の分だけ work/ の元のファイルに残し、それより前の日は snapshots/<名前>/YYYY-MM-DD.jsonl へ移す
  （snapshots は「データをコミット」の手順がもともと丸ごとコミットしている場所なので、仕組み側は変えなくてよい）
- 読む側は lines(名前) を使う：古い日のファイル（日付順）→ 元のファイル の順に1行ずつ返すので、分ける前の1本のファイルと同じ並びになる
- 移す処理は何度やっても同じ結果になる（途中で止まっても、次の回で重複なく続きから移す）
使い方：python src/scripts/livelog.py  （refresh.sh の最初に1回）
"""
import datetime as dt, glob, json, os

ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")
ARCH = os.path.join(ROOT, "snapshots")
NAMES = ("live_log", "odds_history")
KEEP_DAYS = 2          # 今日と昨日は元のファイルに残す（予想の更新・取得回数の数え直しは今日の分しか読まない）


def current(name):
    return os.path.join(W, f"{name}.jsonl")


def day_files(name):
    return sorted(glob.glob(os.path.join(ARCH, name, "????-??-??.jsonl")))


def lines(name):
    """分ける前の1本のファイルと同じ順に、全部の行を返す（行末の改行つき）"""
    for fn in day_files(name):
        with open(fn, encoding="utf-8") as f:
            yield from f
    if os.path.exists(current(name)):
        with open(current(name), encoding="utf-8") as f:
            yield from f


def records(name):
    for line in lines(name):
        if line.strip():
            yield json.loads(line)


def _write(fn, text):
    tmp = fn + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, fn)


def rotate(name, today=None):
    cur = current(name)
    if not os.path.exists(cur):
        return 0
    today = today or dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).date()
    cutoff = str(today - dt.timedelta(days=KEEP_DAYS - 1))      # この日より前を移す
    keep, move = [], {}
    with open(cur, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            if not line.endswith("\n"):
                line += "\n"
            day = json.loads(line).get("day") or ""
            if day and day < cutoff:
                move.setdefault(day, []).append(line)
            else:
                keep.append(line)
    if not move:
        return 0
    os.makedirs(os.path.join(ARCH, name), exist_ok=True)
    for day, ls in sorted(move.items()):
        fn = os.path.join(ARCH, name, f"{day}.jsonl")
        old = open(fn, encoding="utf-8").read() if os.path.exists(fn) else ""
        have = set(old.splitlines(keepends=True))
        add = [l for l in ls if l not in have]      # 前の回が途中で止まって移し済みの行は足さない
        if add:
            _write(fn, old + "".join(add))
    _write(cur, "".join(keep))                      # 日ごとのファイルを書き終えてから元のファイルを短くする
    return sum(len(v) for v in move.values())


if __name__ == "__main__":
    for n in NAMES:
        k = rotate(n)
        if k:
            print(f"livelog: {n} の {k} 行を日ごとのファイル（snapshots/{n}/）へ移した")
