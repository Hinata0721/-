"""（試し）当日すでに終わったレースの情報：同じ場の前のレースの結果、その選手の当日の前走。
本番は当日の全レースの結果を取っていないため、使うなら取得を増やす必要がある。効き目を測るためだけのもの。
出力：$C13_DATA/intra.parquet（date,jcd,rno,lane）"""
import os
import numpy as np, pandas as pd

D = os.environ["C13_DATA"]
KEY = ["date", "jcd", "rno"]
PTS = np.array([0, 10, 8, 6, 4, 2, 1], dtype=float)


def build():
    kb = pd.read_parquet(f"{D}/k_boats.parquet"); kb["date"] = pd.to_datetime(kb.date)
    kr = pd.read_parquet(f"{D}/k_races.parquet"); kr["date"] = pd.to_datetime(kr.date)
    kb["course"] = kb.course.fillna(kb.lane)
    kb["fin"] = kb.finish.fillna(0).astype(int).clip(0, 6); kb["pts"] = PTS[kb.fin.values]
    w = kb[kb.fin == 1][KEY + ["course", "lane"]].rename(columns={"course": "wc", "lane": "wl"}).drop_duplicates(KEY)
    r = kr[KEY + ["tri_pay"]].merge(w, on=KEY, how="left")
    r["c1"] = (r.wc == 1).astype(float); r["l1"] = (r.wl == 1).astype(float)
    r["lp"] = np.log(r.tri_pay.clip(100, None) / 100).fillna(0); r["v"] = r.tri_pay.notna().astype(float)
    st = kb.st_race.where((kb.st_race >= 0) & (kb.st_race < 1))
    sts = kb.assign(s=st.fillna(0), sn=st.notna().astype(float)).groupby(KEY)[["s", "sn"]].sum().reset_index()
    r = r.merge(sts, on=KEY, how="left").sort_values(KEY)
    g = r.groupby(["date", "jcd"])
    for c in ("v", "c1", "l1", "lp", "s", "sn"):
        r["cum_" + c] = g[c].cumsum() - r[c]  # そのレースより前（同じ日・同じ場）
    V = pd.DataFrame(dict(date=r.date, jcd=r.jcd, rno=r.rno, id_n=r.cum_v,
                          id_c1=(r.cum_c1 + 0.55 * 3) / (r.cum_v + 3), id_l1=(r.cum_l1 + 0.55 * 3) / (r.cum_v + 3),
                          id_lp=(r.cum_lp + 3.3 * 3) / (r.cum_v + 3), id_st=(r.cum_s + 0.16 * 6) / (r.cum_sn + 6)))
    # 選手の当日の前走（同じ日・より前のレース番号）
    b = kb[["date", "jcd", "rno", "toban", "pts", "st_race", "course", "lane"]].sort_values(["toban", "date", "rno"])
    b["pr_pts"] = b.groupby(["toban", "date"]).pts.shift(1)
    b["pr_st"] = b.groupby(["toban", "date"]).st_race.shift(1)
    b["pr_n"] = b.groupby(["toban", "date"]).cumcount()
    B = b[KEY + ["lane", "pr_pts", "pr_st", "pr_n"]]
    X = pd.read_parquet(f"{D}/feat.parquet", columns=KEY + ["lane"])
    X = X.merge(V, on=KEY, how="left").merge(B, on=KEY + ["lane"], how="left")
    X.to_parquet(f"{D}/intra.parquet"); print(X.describe().T[["mean", "count"]])


if __name__ == "__main__":
    build()
