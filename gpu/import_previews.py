"""Public 直前情報 (BoatraceOpenAPI/previews, MIT, gh-pages clone in ext/previews) -> work/lab_previews.parquet, one row per boat.
Then: coverage against the official results (k_races) for 2022-01-01..2026-12-06, and agreement with the K-file values that
features.parquet uses (exhibition time, wind, wave), and with production's own live snapshots (Dec 2026) where available."""
import glob, gzip, json, os
import numpy as np, pandas as pd
ROOT = os.environ["YOSO_ROOT"]; W = os.path.join(ROOT, "work")
rows = []
for fn in sorted(glob.glob(os.path.join(ROOT, "ext", "previews", "docs", "v3", "20*", "*.json"))):
    d = os.path.basename(fn)[:8]
    if not ("20220101" <= d <= "20261206"): continue
    for r in json.load(open(fn, encoding="utf-8")).get("previews", []):
        for b in r.get("boats") or []:
            rows.append((r["date"], r["stadium_number"], r["number"], b.get("racer_boat_number"), b.get("racer_course_number"), b.get("racer_start_timing"),
                         b.get("racer_weight"), b.get("racer_weight_adjustment"), b.get("racer_exhibition_time"), b.get("racer_tilt_adjustment"),
                         r.get("wind_speed"), r.get("wind_direction_number"), r.get("wave_height"), r.get("weather_number"), r.get("air_temperature"), r.get("water_temperature")))
p = pd.DataFrame(rows, columns=["date", "jcd", "rno", "lane", "pv_course", "pv_st", "pv_weight", "pv_wadj", "pv_ex", "pv_tilt",
                                "pv_wind", "pv_wdir", "pv_wave", "pv_weather", "pv_air", "pv_water"])
p["date"] = pd.to_datetime(p.date)
for c in p.columns[1:]: p[c] = pd.to_numeric(p[c], errors="coerce")
p = p.drop_duplicates(["date", "jcd", "rno", "lane"]).dropna(subset=["lane"]); p["lane"] = p.lane.astype(int)
p.to_parquet(os.path.join(W, "lab_previews.parquet"), index=False)

kr = pd.read_parquet(f"{W}/k_races.parquet", columns=["date", "jcd", "rno", "wind", "wave"]); kr["date"] = pd.to_datetime(kr.date)
kr = kr[kr.date <= "2026-12-06"]
kb = pd.read_parquet(f"{W}/k_boats.parquet", columns=["date", "jcd", "rno", "lane", "ex_time", "course", "st_race"]); kb["date"] = pd.to_datetime(kb.date)
pr = p.groupby(["date", "jcd", "rno"]).agg(n=("lane", "size"), n_st=("pv_st", "count"), n_course=("pv_course", "count"), n_ex=("pv_ex", "count"),
                                           wind=("pv_wind", "first"), wave=("pv_wave", "first")).reset_index()
m = kr.merge(pr, on=["date", "jcd", "rno"], how="left", suffixes=("_k", "_pv"))
print(f"races in results 2022-01-01..2026-12-06: {len(m)}; with a preview: {m.n.notna().mean():.4f}; "
      f"with 6 exhibition ST: {(m.n_st == 6).mean():.4f}; 6 exhibition courses: {(m.n_course == 6).mean():.4f}; 6 exhibition times: {(m.n_ex == 6).mean():.4f}")
days = kr.groupby("date").size(); pdays = pr.groupby("date").size()
miss_day = days.index.difference(pdays.index); print(f"race days {len(days)}, days with no preview at all {len(miss_day)}: {[str(x.date()) for x in miss_day[:15]]}")
vm = kr.groupby(["date", "jcd"]).size().reset_index()[["date", "jcd"]].merge(pr.groupby(["date", "jcd"]).size().rename("x").reset_index(), how="left")
print(f"venue-days {len(vm)}, missing {vm.x.isna().sum()}; races missing inside covered venue-days {(m.n.isna().sum() - 0)}")
print("missing races by year:", m.assign(y=m.date.dt.year, miss=m.n.isna()).groupby("y").miss.agg(["sum", "mean"]).round(4).to_dict("index"))
# agreement with the K file
b = kb.merge(p[["date", "jcd", "rno", "lane", "pv_ex", "pv_course", "pv_st"]], on=["date", "jcd", "rno", "lane"], how="inner")
e = b.dropna(subset=["ex_time", "pv_ex"]); e = e[(e.ex_time > 0) & (e.pv_ex > 0)]
print(f"exhibition time, K file vs preview: boats {len(e)}, identical {(np.isclose(e.ex_time, e.pv_ex)).mean():.4f}, |diff|>0.02 {((e.ex_time - e.pv_ex).abs() > 0.02).mean():.4f}")
w = m.dropna(subset=["wind_k", "wind_pv"]); print(f"wind m, K vs preview: races {len(w)}, identical {(w.wind_k == w.wind_pv).mean():.4f}, within 1m {((w.wind_k - w.wind_pv).abs() <= 1).mean():.4f}, "
      f"K>4 vs preview>4 disagree {((w.wind_k > 4) != (w.wind_pv > 4)).mean():.4f}")
v = m.dropna(subset=["wave_k", "wave_pv"]); print(f"wave cm, K vs preview: identical {(v.wave_k == v.wave_pv).mean():.4f}, within 1cm {((v.wave_k - v.wave_pv).abs() <= 1).mean():.4f}")
c = b.dropna(subset=["course", "pv_course"]); print(f"exhibition course = actual race course: {(c.course == c.pv_course).mean():.4f}")
s = b.dropna(subset=["st_race", "pv_st"]); print(f"exhibition ST vs race ST: corr {np.corrcoef(s.st_race, s.pv_st)[0, 1]:.3f}")
# vs production's live snapshots (taken before the deadline), Dec 2026
snap = []
for fn in sorted(glob.glob(os.path.join(ROOT, "snapshots", "2026", "12", "*.jsonl.gz"))):
    for l in gzip.open(fn, "rt", encoding="utf-8"):
        try: s_ = json.loads(l)
        except Exception: continue
        bi = s_.get("beforeinfo")
        if isinstance(bi, str):
            try: import ast; bi = ast.literal_eval(bi)
            except Exception: bi = None
        if not isinstance(bi, dict): continue
        for ln, bx in (bi.get("boats") or {}).items():
            st = (bi.get("st") or {}).get(ln) or {}
            snap.append((s_["day"], int(s_["jcd"]), int(s_["rno"]), int(ln), s_.get("at"), bx.get("ex_time"), st.get("course"), st.get("st"), (bi.get("weather") or {}).get("wind")))
if snap:
    sn = pd.DataFrame(snap, columns=["date", "jcd", "rno", "lane", "at", "s_ex", "s_course", "s_st", "s_wind"]); sn["date"] = pd.to_datetime(sn.date)
    sn = sn.sort_values("at").drop_duplicates(["date", "jcd", "rno", "lane"], keep="last")
    j = sn.merge(p, on=["date", "jcd", "rno", "lane"], how="inner")
    for a, bcol in (("s_ex", "pv_ex"), ("s_course", "pv_course"), ("s_st", "pv_st"), ("s_wind", "pv_wind")):
        q = j[[a, bcol]].apply(pd.to_numeric, errors="coerce").dropna(); q = q[q[a] != 0] if a == "s_ex" else q
        print(f"live snapshot {a} vs preview {bcol}: boats {len(q)}, identical {np.isclose(q[a], q[bcol]).mean():.4f}")
else:
    print("no usable live snapshots")
