"""2026-01-01〜2026-10-18 の1回だけの採点（凍結した設定 frozen/c13_frozen.json と最終モデルで）。
- 実行前に凍結ファイルのハッシュを確かめる。結果ファイル（result_2026.json）があれば採点し直さず、それを表示するだけ。
- 本番の形（work/bt_test_mix13p5.csv.gz・同じ期間）と同じ数え方で並べる（返還は数えない。参考に返還込みも出す）。
本番のファイルは読むだけで、何も書き換えない。"""
import os, sys, json, hashlib, pickle
import numpy as np, pandas as pd, lightgbm as lgb
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from c13_model import load, feat_cols, tensor, PERMS
from c13_eval import eligible, stakes, top13
import c13_select as SEL, c13_payout as PAY

D = os.environ["C13_DATA"]
ROOT = os.path.dirname(os.path.dirname(HERE))
FZ = f"{HERE}/frozen"
DRY = os.environ.get("C13_DRYRUN") == "1"   # コードが最後まで動くかの空回し（2025年後半。最終モデルが学習に使った期間なので成績に意味はない）
OUT = f"{HERE}/result_2026.json" if not DRY else os.path.join(D, "dryrun_2025h2.json")
S, E = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-18")) if not DRY else (pd.Timestamp("2025-07-01"), pd.Timestamp("2025-12-31"))
PROD = "work/bt_test_mix13p5.csv.gz" if not DRY else "work/bt_valid_mix13p5.csv.gz"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    if os.path.exists(OUT):
        print("採点は済んでいます（1回だけ）。結果：", OUT); print(open(OUT, encoding="utf-8").read()); return
    cfg = json.load(open(f"{FZ}/c13_frozen.json", encoding="utf-8"))
    for fn, h in cfg["hashes"].items():
        assert sha(f"{FZ}/{fn}") == h, f"凍結ファイルが変わっています: {fn}"
    X, R = load()
    cols = feat_cols(X); F = tensor(X, cols)
    m = ((R.date >= S) & (R.date <= E)).to_numpy()
    Rt = R[m].reset_index(drop=True); Xt = X[np.repeat(m, 6)].reset_index(drop=True)
    Ps = []
    for seed in cfg["seeds"]:
        ch = pickle.load(open(f"{D}/final/chain_seed{seed}.pkl", "rb"))
        assert ch.cols == cols
        Ps.append(ch.predict(F[m]))
    P = np.mean(Ps, 0)
    M, o = SEL.meta_X(P, Xt)
    meta = lgb.Booster(model_file=f"{FZ}/{cfg['meta_file']}")
    hitp = meta.predict(M[meta.feature_name()])
    pm = lgb.Booster(model_file=f"{FZ}/{cfg['payout_file']}")
    od, o13 = PAY.predict13(pm, cfg["payout_smear"], P, Xt)
    assert (o13 == o[:, :13]).all()
    ps = np.take_along_axis(P, o13, 1)
    evr = SEL.ev(ps, od, cfg["ev_power"])
    score = SEL.sel_score(hitp, evr, cfg["lam"])
    el = eligible(Xt, Rt)
    sel = el & (score >= cfg["thr"])
    days = Rt.date.nunique()
    # 採点
    code = PERMS[:, 0] * 36 + PERMS[:, 1] * 6 + PERMS[:, 2]
    y = (Rt.y1 * 36 + Rt.y2 * 6 + Rt.y3).to_numpy()
    kb = pd.read_parquet(f"{D}/k_boats.parquet", columns=["date", "jcd", "rno", "lane", "finish_raw"]); kb["date"] = pd.to_datetime(kb.date)
    kb = kb[kb.finish_raw.astype(str).str[0].isin(list("FLK"))]
    back = {(d, j, r): set() for d, j, r in []}
    for d, j, r, l in zip(kb.date, kb.jcd, kb.rno, kb.lane): back.setdefault((d, j, r), set()).add(int(l) - 1)
    rows = []
    for i in np.where(sel)[0]:
        oo = o[i, :13]; p = P[i, oo]
        s = stakes(p, cfg["power"], cfg["budget"])
        hit = code[oo] == y[i]
        ret = float((s[hit] / 100 * Rt.tri_pay[i]).sum())
        bk = back.get((Rt.date[i], Rt.jcd[i], Rt.rno[i]), set())
        refund = float(sum(s[k] for k, c in enumerate(oo) if set(PERMS[c]) & bk and not hit[k]))
        rows.append(dict(date=str(Rt.date[i].date()), jcd=int(Rt.jcd[i]), rno=int(Rt.rno[i]), score=float(score[i]), hitp=float(hitp[i]), ev=float(evr[i]), conf13=float(p.sum()),
                         tri=Rt.tri[i], tri_pay=float(Rt.tri_pay[i]), hit=bool(hit.any()), inv=int(s.sum()), ret=ret, refund=refund,
                         combos=" ".join("%d-%d-%d" % tuple(PERMS[c] + 1) for c in oo), stakes=" ".join(map(str, s))))
    B = pd.DataFrame(rows)
    B.to_csv(f"{HERE}/bets_2026.csv.gz" if not DRY else os.path.join(D, "dryrun_bets.csv.gz"), index=False)
    mine = dict(n=len(B), per_day=len(B) / days, hit=float(B.hit.mean()), roi=float(B.ret.sum() / B.inv.sum()),
                roi_with_refund=float((B.ret.sum() + B.refund.sum()) / B.inv.sum()), days=int(days))
    # 本番の形（同じ期間・同じ数え方）
    pr = pd.read_csv(f"{ROOT}/{PROD}"); pr = pr[(pr.date >= str(S.date())) & (pr.date <= str(E.date()))]
    prod = dict(n=len(pr), per_day=len(pr) / days, hit=float(pr.a_hit.mean()), roi=float(pr.a_ret.sum() / pr.a_inv.sum()))
    # 同じレースの重なり
    kp = set(zip(pr.date, pr.jcd, pr.rno)); km = set(zip(B.date, B.jcd, B.rno))
    both = kp & km
    Bb = B[[k in both for k in zip(B.date, B.jcd, B.rno)]]; Bo = B[[k not in kp for k in zip(B.date, B.jcd, B.rno)]]
    po = pr[[k not in km for k in zip(pr.date, pr.jcd, pr.rno)]]
    # 月ごと
    B["m"] = B.date.str.slice(0, 7); pr = pr.assign(m=pr.date.str.slice(0, 7))
    mon = []
    for mm, g in B.groupby("m"):
        q = pr[pr.m == mm]; nd = Rt.date[Rt.date.dt.strftime("%Y-%m") == mm].nunique()
        mon.append(dict(month=mm, new_per_day=len(g) / nd, new_hit=g.hit.mean(), new_roi=g.ret.sum() / g.inv.sum(),
                        prod_per_day=len(q) / nd, prod_hit=q.a_hit.mean(), prod_roi=q.a_ret.sum() / q.a_inv.sum()))
    # ばらつき（日ごとに引き直す）
    rng = np.random.default_rng(0); dd = B.date.unique(); g = B.groupby("date")
    agg = g.agg(h=("hit", "sum"), n=("hit", "size"), r=("ret", "sum"), i=("inv", "sum")).loc[dd]
    bs = []
    for _ in range(2000):
        s_ = agg.iloc[rng.integers(0, len(agg), len(agg))].sum(); bs.append((s_.h / s_.n, s_.r / s_.i))
    bs = np.array(bs)
    res = dict(span=f"{S.date()}〜{E.date()}", dryrun=DRY, frozen_sha=cfg["hashes"], new=mine, prod_file=prod,
               prod_user=dict(per_day=17.99, hit=0.8170, roi=0.8820, note="ユーザー提示の本番の成績（本番の重みで2026年に当てたもの）"),
               ci95=dict(hit=[float(np.quantile(bs[:, 0], .025)), float(np.quantile(bs[:, 0], .975))],
                         roi=[float(np.quantile(bs[:, 1], .025)), float(np.quantile(bs[:, 1], .975))]),
               overlap=dict(both=len(both), new_only=len(Bo), prod_only=len(po),
                            both_new_hit=float(Bb.hit.mean()) if len(Bb) else None,
                            new_only_hit=float(Bo.hit.mean()) if len(Bo) else None, new_only_roi=float(Bo.ret.sum() / Bo.inv.sum()) if len(Bo) else None,
                            prod_only_hit=float(po.a_hit.mean()) if len(po) else None, prod_only_roi=float(po.a_ret.sum() / po.a_inv.sum()) if len(po) else None),
               monthly=mon, goal=dict(per_day=18, hit=0.88, roi=0.90))
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
