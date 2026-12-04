"""data/results_all_races.csv.gz（全レースの結果。検証用）に、まだ入っていない日を足す（2026-12-04）。

- 入力：work/k_races.parquet（parse.py の出力。raw/K の全ファイル）。
- 既にある行は一文字も変えない（日付ごとの行をそのまま残す）。表に無い日だけ k_races から足し、日付順に並べ直す。
- 足す前に、既にある日のいくつかで k_races と行数・3連単・払戻が一致するか確かめ、違えば書き換えずに止める。
"""
import gzip, io, os, sys
import pandas as pd

ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
F = f"{ROOT}/data/results_all_races.csv.gz"
COLS = ["date", "jcd", "rno", "kimarite", "weather", "wind_dir", "wind", "wave", "tan", "tan_pay", "exa", "exa_pay",
        "qui", "qui_pay", "trio", "trio_pay", "tri", "tri_pay", "tri_pop"]

def main():
    text = gzip.open(F, "rt", encoding="utf-8").read()
    lines = text.splitlines()
    header, body = lines[0], lines[1:]
    assert header == ",".join(COLS), header
    by_date = {}
    for ln in body:
        by_date.setdefault(ln[:10], []).append(ln)
    k = pd.read_parquet(f"{ROOT}/work/k_races.parquet")
    k["date"] = k["date"].astype(str).str[:10]
    old = pd.read_csv(io.StringIO(text))
    # 照合：既にある日（最初・途中・最後から数日）で一致するか
    chk = sorted(by_date)[:3] + sorted(by_date)[len(by_date) // 2:len(by_date) // 2 + 3] + sorted(by_date)[-3:]
    for d in chk:
        a = old[old.date == d][["jcd", "rno", "tri", "tri_pay"]].reset_index(drop=True)
        b = k[k.date == d][["jcd", "rno", "tri", "tri_pay"]].reset_index(drop=True)
        same = len(a) == len(b) and (a.jcd.values == b.jcd.values).all() and (a.rno.values == b.rno.values).all() \
            and (a.tri.fillna("").values == b.tri.fillna("").values).all() \
            and ((a.tri_pay.fillna(-1).values == b.tri_pay.astype(float).fillna(-1).values)).all()
        if not same:
            print(f"rebuild_results_csv: {d} が k_races と一致しないので書き換えません（{len(a)}行 vs {len(b)}行）"); sys.exit(1)
    new_dates = sorted(set(k.date) - set(by_date))
    add = k[k.date.isin(new_dates)][COLS].copy()
    add["tan"] = pd.to_numeric(add["tan"], errors="coerce").astype("Int64")
    for c in ["tan_pay", "exa_pay", "qui_pay", "trio_pay", "tri_pay", "tri_pop"]:
        add[c] = pd.to_numeric(add[c], errors="coerce").astype(float)
    for d, g in add.groupby("date", sort=False):
        by_date[d] = g.to_csv(index=False, header=False, lineterminator="\n").splitlines()
    out = "\n".join([header] + [ln for d in sorted(by_date) for ln in by_date[d]]) + "\n"
    with gzip.open(F, "wt", encoding="utf-8", compresslevel=9) as f:
        f.write(out)
    print(f"rebuild_results_csv: 足した日 {len(new_dates)}（{', '.join(new_dates)}）、行 {len(add)}、"
          f"全体 {sum(len(v) for v in by_date.values())}行・{len(by_date)}日 {min(by_date)}〜{max(by_date)}")

if __name__ == "__main__":
    main()
