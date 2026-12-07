"""Dump everything the PC's CPU predictor saw and produced for one day, so another machine can diff it step by step.
Writes lab/debug/<YYYYMMDD>/:
  inputs.csv.gz     one row per boat: every column the models read (network fx, LightGBM fx + ctx, skip-rule columns), as passed in
  hist.npz          history features per boat: S (n,6,15,26), sday, sjcd, ok, tobans, jcd, rno
  probs.csv.gz      one row per race: final 120 trifecta probabilities (blend), plus win probabilities from each part
  probs_parts.npz   C_final, C_nn (history network, 30 seeds), C_gbm (LightGBM, 9 seeds), keys
  provenance.json   data files used (size, sha256, rows, last date), rows of k_boats before the day, code commit, library versions
Usage: YOSO_ROOT=<repo> python lab/debug_dump.py 2026-11-26"""
import hashlib, json, os, platform, subprocess, sys
import numpy as np, pandas as pd
ROOT = os.environ["YOSO_ROOT"]; sys.path.insert(0, os.path.join(ROOT, "src", "scripts")); sys.path.insert(0, os.path.join(ROOT, "lab"))
import mixmodel as MX, labmodel as LM, histfeat
W = os.path.join(ROOT, "work"); day = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2026-11-26")
OUT = os.path.join(ROOT, "lab", "debug", f"{day:%Y%m%d}"); os.makedirs(OUT, exist_ok=True)

M = LM.load()
kb = pd.read_parquet(f"{W}/k_boats.parquet"); kb["date"] = pd.to_datetime(kb.date)
bb = pd.read_parquet(f"{W}/b_boats.parquet"); bb["date"] = pd.to_datetime(bb.date)
fe = pd.read_parquet(f"{W}/features.parquet")
part = fe[fe.date == day].copy()
part = part[part.groupby(["jcd", "rno"])["lane"].transform("size") == 6].sort_values(["jcd", "rno", "lane"])
rst = MX.rating_state(kb, bb, day, cache=os.path.join(W, "lab_rating_cache.npz"))
df = MX.flags(MX.add_rating_feats(part, rst)).sort_values(["jcd", "rno", "lane"]).reset_index(drop=True)

full = (df.groupby(["jcd", "rno"])["lane"].transform("size") == 6) & (df.groupby(["jcd", "rno"])["ex_time"].transform("count") == 6)
d6 = df[full.values].reset_index(drop=True); n = len(d6) // 6
cols = ["date", "jcd", "rno", "lane", "toban", "motor"] + M["meta"]["fx"] + M["gb"][0]["fx"] + M["gb"][0]["ctx"] + ["motor_2", "rc_n", "wind", "ex_time"]
cols = list(dict.fromkeys(c for c in cols if c in df.columns))
df[cols].to_csv(os.path.join(OUT, "inputs.csv.gz"), index=False, float_format="%.10g")

tob = d6["toban"].to_numpy().astype(int).reshape(n, 6); k6 = d6.iloc[::6][["jcd", "rno"]].reset_index(drop=True)
S, sday, sjcd, ok = histfeat.history_for_day(kb, tob, day, M["meta"]["HN"])
np.savez_compressed(os.path.join(OUT, "hist.npz"), S=S, sday=sday, sjcd=sjcd, ok=ok, tobans=tob, jcd=k6.jcd.values, rno=k6.rno.values)

Cn = LM.nn_probs(d6, kb, M); Cg = LM.gbm_probs(d6, M); C = LM.blend(Cn, Cg, M["rules"]["model"]["w_hist"])
np.savez_compressed(os.path.join(OUT, "probs_parts.npz"), C_final=C, C_nn=Cn, C_gbm=Cg, jcd=k6.jcd.values, rno=k6.rno.values)
win = lambda X: np.stack([X[:, LM.WIN_OF == b].sum(1) for b in range(6)], 1)
pr = pd.concat([k6, pd.DataFrame(C, columns=LM.PERM_STR),
                pd.DataFrame(win(Cn), columns=[f"nn_win{b}" for b in range(1, 7)]), pd.DataFrame(win(Cg), columns=[f"gbm_win{b}" for b in range(1, 7)])], axis=1)
pr.insert(0, "date", f"{day:%Y-%m-%d}"); pr.to_csv(os.path.join(OUT, "probs.csv.gz"), index=False, float_format="%.10g")

def fileinfo(p):
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    try:
        d = pd.read_parquet(p, columns=["date"]); extra = dict(rows=len(d), last_date=str(pd.to_datetime(d.date).max().date()))
    except Exception: extra = {}
    return dict(bytes=os.path.getsize(p), sha256=h, **extra)
kbb = kb[kb.date < day]
def frame_hash(x): return hashlib.sha256(pd.util.hash_pandas_object(x.reset_index(drop=True), index=False).values.tobytes()).hexdigest()
import lightgbm, scipy
prov = dict(day=f"{day:%Y-%m-%d}", races_in_dump=n, boats_in_inputs=len(df),
            code_commit=subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            data_from_repo_commit="ab86804e (main 'refresh 2026-12-06T15:16Z'); raw files parsed on this PC with parse.py, then features.py",
            files={f: fileinfo(os.path.join(W, f)) for f in ("k_boats.parquet", "b_boats.parquet", "k_races.parquet", "features.parquet")},
            k_boats_before_day=dict(rows=len(kbb), hash_of_history_columns=frame_hash(kbb.sort_values(["date", "jcd", "rno", "lane"])[histfeat.COLS[:-1] + ["ex_time"]].astype(str))),
            features_rows_for_day=dict(rows=len(part), hash=frame_hash(part.sort_values(["jcd", "rno", "lane"]).astype(str))),
            rating_state=dict(asof=str(rst["asof"]), rows=int(rst["rows"])),
            versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, lightgbm=lightgbm.__version__,
                          os=platform.platform()),
            env=dict(PYTHONUTF8=os.environ.get("PYTHONUTF8")))
json.dump(prov, open(os.path.join(OUT, "provenance.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(prov, indent=1, ensure_ascii=False))
