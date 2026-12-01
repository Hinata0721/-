import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""Use 直前情報 (展示ST, 展示進入, 部品交換) and 締切時オッズ for candidate races.
Filters are chosen on VALID only, then applied once to TEST."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/src/scripts")
from scrape_official import fetch, parse_beforeinfo, parse_odds3t
from model import PERMS, wilson

W = ROOT + "/work"
CFG = json.load(open(f"{W}/engine_config.json"))
N, THR = 12, json.load(open(f"{W}/thr_v2.json"))["thr"]

def enrich(nm):
    r = pd.read_pickle(f"{W}/races_{nm}_v2.pkl"); r = r[r.date <= "2026-11-30"]
    c = np.array([x[N - 1] for x in r.cum])
    s = r[(c >= THR) & r.valid].copy(); s["conf"] = c[(c >= THR) & r.valid.values]
    rows = []
    for _, x in s.iterrows():
        hd = x["date"].strftime("%Y%m%d"); j, n = int(x.jcd), int(x.rno)
        bi = fetch("beforeinfo", hd, j, n); od = fetch("odds3t", hd, j, n)
        if bi is None or od is None:
            rows.append(dict(have=False)); continue
        b = parse_beforeinfo(bi); o, lab = parse_odds3t(od)
        axis = int(np.argmax(x.p1)) + 1
        st = b["st"]
        sts = {l: v["st"] for l, v in st.items() if v.get("st") is not None}
        axis_st = sts.get(axis)
        st_rank = 1 + sum(1 for l, v in sts.items() if l != axis and v is not None and abs(v) < abs(axis_st)) if axis_st is not None else None
        waku = all(v.get("course") == l for l, v in st.items()) if st else None
        axis_course = st.get(axis, {}).get("course") if st else None
        parts_axis = b["boats"].get(axis, {}).get("parts", "")
        tick = [tuple(int(v) + 1 for v in PERMS[i]) for i in x.order[:N]]
        todds = [o.get(f"{a}-{bb}-{cc}") for a, bb, cc in tick]
        probs = np.sort(np.array(x.cum))  # not used
        pvals = np.diff(np.concatenate([[0], np.array(x.cum[:N])]))
        ev = float(np.nansum([p * (od_ or 0) for p, od_ in zip(pvals, todds)])) / N  # expected return per 1 yen
        rows.append(dict(have=True, axis=axis, axis_st=axis_st, axis_st_rank=st_rank, waku=waku, axis_course=axis_course,
                         parts_axis=parts_axis, flying_axis=(axis_st is not None and axis_st < 0),
                         min_odds=np.nanmin([v for v in todds if v] or [np.nan]), ev=ev, odds_label=lab,
                         wind_bi=b["weather"].get("wind"), wave_bi=b["weather"].get("wave")))
    e = pd.concat([s.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    e["hit"] = e.rank_actual <= N
    e["pay"] = np.where(e.hit, e.tri_pay, 0)
    return e

def summ(d, label):
    n = len(d); k = int(d.hit.sum()); lo, hi = wilson(k, n)
    roi = d.pay.sum() / (n * N * 100) if n else np.nan
    return dict(filter=label, races=n, hit=round(k / n, 3) if n else None, ci=f"{lo*100:.1f}-{hi*100:.1f}" if n else "", roi=round(roi, 3))

def table(e):
    e = e[e.have]
    out = [summ(e, "全候補")]
    out.append(summ(e[e.axis_course == e.axis], "軸艇が展示で枠なり進入"))
    out.append(summ(e[e.waku == True], "全艇が展示で枠なり"))
    out.append(summ(e[e.axis_st_rank.fillna(9) <= 2], "軸艇の展示ST 2位以内"))
    out.append(summ(e[e.axis_st_rank.fillna(9) <= 3], "軸艇の展示ST 3位以内"))
    out.append(summ(e[e.axis_st.abs() <= 0.12], "軸艇の展示ST 0.12以内"))
    out.append(summ(e[e.parts_axis == ""], "軸艇に部品交換なし"))
    out.append(summ(e[e.parts_axis != ""], "（参考）軸艇に部品交換あり"))
    out.append(summ(e[e.wind_bi.fillna(0) <= 4], "風速4m以下"))
    out.append(summ(e[e.wind_bi.fillna(0) >= 5], "（参考）風速5m以上"))
    out.append(summ(e[e.ev >= 0.8], "締切時オッズ期待値0.8以上"))
    out.append(summ(e[e.ev >= 0.9], "締切時オッズ期待値0.9以上"))
    out.append(summ(e[e.ev < 0.8], "（参考）期待値0.8未満"))
    return pd.DataFrame(out)

if __name__ == "__main__":
    pd.set_option("display.width", 200)
    which = sys.argv[1]
    e = enrich(which); e.to_pickle(f"{W}/extra_{which}_v2.pkl")
    print(which.upper(), e.have.sum(), "/", len(e)); print(table(e).to_string())
