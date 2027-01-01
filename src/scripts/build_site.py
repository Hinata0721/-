import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""Assemble site data (backtest + live) and write site/index.html from template."""
import json, os, sys, datetime as dt
import numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/src/scripts")
from model import wilson

W = ROOT + "/work"
VEN = {1:'桐生',2:'戸田',3:'江戸川',4:'平和島',5:'多摩川',6:'浜名湖',7:'蒲郡',8:'常滑',9:'津',10:'三国',11:'びわこ',12:'住之江',13:'尼崎',14:'鳴門',15:'丸亀',16:'児島',17:'宮島',18:'徳山',19:'下関',20:'若松',21:'芦屋',22:'福岡',23:'唐津',24:'大村'}

def agg(d, N):
    n = len(d); k = int(d.hit.sum()); lo, hi = wilson(k, n) if n else (None, None)
    return dict(n=n, k=k, hit=k / n if n else None, lo=lo, hi=hi,
                roi=float(d.pay.sum() / (n * N * 100)) if n else None,
                ref=n < 100)

def sel_frame(nm, cfg):
    r = pd.read_pickle(f"{W}/races_{nm}.pkl")
    N = cfg["N"]
    c = np.array([x[N - 1] for x in r.cum])
    s = r[(c >= cfg["thr"]) & r.valid].copy()
    s["conf"] = c[(c >= cfg["thr"]) & r.valid.values]
    ex = f"{W}/extra_{nm}.pkl"
    if cfg.get("filters") and os.path.exists(ex):
        e = pd.read_pickle(ex)
        e = e.set_index(["date", "jcd", "rno"])
        s = s.set_index(["date", "jcd", "rno"]).join(e[["have", "axis_course", "axis", "parts_axis", "axis_st_rank", "wind_bi", "ev"]], how="left").reset_index()
        for f in cfg["filters"]:
            if f == "axis_waku": s = s[(s.axis_course == s.axis)]
            if f == "no_parts": s = s[s.parts_axis.fillna("") == ""]
            if f.startswith("st_rank<="): s = s[s.axis_st_rank.fillna(9) <= int(f.split("<=")[1])]
            if f.startswith("wind<="): s = s[s.wind_bi.fillna(0) <= int(f.split("<=")[1])]
    s["hit"] = s.rank_actual <= N
    s["pay"] = np.where(s.hit, s.tri_pay, 0)
    return s, int(r.valid.sum())

def with_csp(html):
    """ページに Content-Security-Policy を入れる。動かしてよいスクリプトはこのページに書いた <script> だけ（中身のハッシュで指定）。
    ほかから紛れ込んだスクリプト・外部スクリプト・埋め込み・フォーム送信は動かない。読み込み先は自分のサイトと Google Fonts だけ。"""
    import base64, hashlib, re
    hs = [m.group(1) for m in re.finditer(r"<script>(.*?)</script>", html, re.S)]
    if not hs or "Content-Security-Policy" in html:
        return html
    sha = " ".join("'sha256-%s'" % base64.b64encode(hashlib.sha256(h.encode("utf-8")).digest()).decode() for h in hs)
    csp = ("default-src 'self'; script-src 'self' %s; worker-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
           "font-src https://fonts.gstatic.com; img-src 'self' data:; media-src 'self'; connect-src 'self'; "
           "object-src 'none'; base-uri 'none'; form-action 'none'; upgrade-insecure-requests") % sha
    meta = '<meta http-equiv="Content-Security-Policy" content="%s">\n<meta name="referrer" content="strict-origin-when-cross-origin">' % csp
    return html.replace('<meta charset="utf-8">', '<meta charset="utf-8">\n' + meta, 1)

# 画面（template.html）が一度も読まない、並行記録・内部用の項目。ページと hist/日付.json の行から外す（2026-12-13）
PAGE_DROP = ("prod", "market15", "ex_st", "chain", "evidence", "ana40", "rec_v3", "margin13", "trio20", "pool20", "allin25",
             "boat_reasons", "flags", "info_flags", "lab", "near", "engine13_error", "entries", "prod22", "engine20_error", "engine25_error", "engine25_m13", "engine56_error",
             "tansho")   # 単勝のおすすめ（別枠）は 2027-01-02 ユーザーの「単勝はいらない」で画面から外した（裏の記録は残す）
# 履歴の行はページに埋め込まない（2026-12-13 ユーザーの指示「絶対今後こんなのダメ」。重さで公開が止まった対策）。
# 全部の日を site/hist/日付.json に分け、履歴で日の欄を開いたときに読む（いちばん新しい日も、開いた直後に読む）。
# これでページの重さは「その日のレース数」だけで決まり、日がたっても増えない
HIST_INLINE_DAYS = 0
# 穴の参考の目は持ち主だけ（2026-12-06 ユーザーの選択）。履歴のデータ（hist/日付.json）にも入れない（2027-01-01）
PAGE_DROP += ("ana", "ana15")
# 非常用の軽量化（refresh.sh が重さチェックで止まりそうなときだけ PAGE_SLIM=1/2 で作り直す。ふだんは 0）
#  1: 今日のレースの「データの取得状況」の表と、レースごとの場の特性（場の欄にも同じものがある）を外す
#  2: さらに、見送りのレースの理由・展開の文を外す（おすすめのレースはそのまま）
PAGE_SLIM = int(os.environ.get("PAGE_SLIM") or 0)

def pred_details(races):
    """履歴に出す行（おすすめ・見送りの参考予想それぞれ新しい50件）について、予想を出した時点の全文を work/pred_detail/日付.json から取り出す。
    履歴の行と同じ判定（同じ時刻 at）のものだけを使い、行に detail=True を付ける（ページはこの印がある行だけ detail/日付.json を読みにいく）。
    中身は predict.py が保存したまま。ここでは書き換えない"""
    # おすすめは、新しい120日分を全部（チケットの「予想の中身」から、どのレースでも理由が読めるように。2027-01-01）。日ごとのファイルなので、開いた日の分だけ読む
    _days = set(sorted({x.get("day") or "" for x in races})[-120:])
    shown = [x for x in races if x.get("state") == "bet" and x.get("day") in _days] + [x for x in races if x.get("state") == "skip" and x.get("combos")][-50:]
    out, cache = {}, {}
    for x in shown:
        day = x.get("day"); f = f"{W}/pred_detail/{day}.json"
        if day not in cache:
            try:
                cache[day] = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else {}
            except Exception as e:
                print("WARN pred_detail", day, e); cache[day] = {}
        d = cache[day].get(f"{x['jcd']}-{x['rno']}")
        if d and d.get("at") == x.get("at"):
            out.setdefault(day, {})[f"{x['jcd']}-{x['rno']}"] = d
            x["detail"] = True
    return out

def main():
    cfg = json.load(open(f"{W}/engine_config.json"))
    # 本番の切り替え（engine_config の switch）を予想と同じ日付で入れる。日付はページに出す予想の日（なければ今日）
    import engine_switch as _ESW
    try:
        _lday = (json.load(open(f"{W}/live_today.json")) or {}).get("day")
    except Exception:
        _lday = None
    _ESW.apply(cfg, _lday)
    N = cfg["N"]
    out = dict(config=cfg)
    out["by_points"] = []  # 旧版の点数別比較は data/history に保存
    def tot(nm):
        # 最終テスト・検証期間の対象レース数（見送り率の分母）。retrain.py が bt_totals.json に書く
        return int(json.load(open(f"{W}/bt_totals.json"))[nm])
    tot_te, tot_va = tot("test"), tot("valid")
    bf = cfg.get("bt_files")   # 2026-12-02〜：レース選びの二段目の過去の検証（csv）。なければ従来の parquet
    if bf:
        bt_te = pd.read_csv(f"{W}/{bf['test']}", parse_dates=["date"]); bt_va = pd.read_csv(f"{W}/{bf['valid']}", parse_dates=["date"])
    else:
        bt_te = pd.read_parquet(f"{W}/bt_test_current.parquet"); bt_va = pd.read_parquet(f"{W}/bt_valid_current.parquet")
    def ag(d, m, total=None):
        s = d[d[f"{m}_n"] > 0]; n = len(s); k = int(s[f"{m}_hit"].sum()); lo, hi = wilson(k, n) if n else (None, None)
        o = dict(n=n, k=k, hit=k / n if n else None, lo=lo, hi=hi, roi=float(s[f"{m}_ret"].sum() / s[f"{m}_inv"].sum()) if n else None,
                 ref=n < 100, pts=float(s[f"{m}_n"].mean()) if n else None)
        if total: o.update(total=total, skip=1 - n / total, days=int(s.date.nunique()))
        return o
    modes = {}
    for m in "a":
        bt_te["venue"] = bt_te.jcd.map(VEN); bt_te["month"] = bt_te.date.dt.strftime("%Y-%m")
        bt_te["cbin"] = pd.cut(bt_te.conf, [0, .70, .72, .75, 1.01], labels=["70%未満", "70〜72%", "72〜75%", "75%以上"])
        modes[m] = dict(test=ag(bt_te, m, tot_te) | dict(span=f"{bt_te.date.min():%Y-%m-%d}〜{bt_te.date.max():%Y-%m-%d}"),
                        valid=ag(bt_va, m, tot_va) | dict(span="2025-07-01〜2025-12-31"),
                        by_venue=sorted([dict(venue=v, **ag(gg, m)) for v, gg in bt_te.groupby("venue")], key=lambda d: -d["n"]),
                        by_conf=[dict(bin=str(b), **ag(gg, m)) for b, gg in bt_te.groupby("cbin", observed=True)],
                        by_month=[dict(month=mo, **ag(gg, m)) for mo, gg in bt_te.groupby("month")])
    out["modes"] = modes
    t = bt_te.rank_actual
    out["tiers"] = dict(honmei=float((t <= cfg["tiers"][0]).mean()), osae=float(((t > cfg["tiers"][0]) & (t <= cfg["tiers"][1])).mean()),
                        ana=float(((t > cfg["tiers"][1]) & (t <= N)).mean()), miss=float((t > N).mean()))
    # live
    live = json.load(open(f"{W}/live_today.json")) if os.path.exists(f"{W}/live_today.json") else None
    # 穴の参考の目は持ち主だけ（2026-12-06 ユーザーの選択）。ページの全員分のデータから外し、site/owner/ana.json に分ける
    ana_owner = {}
    for r in ((live or {}).get("races") or []):
        a_ = r.pop("ana", None)
        r.pop("ana15", None)  # 穴専用15点は 2026-12-13 ユーザーの依頼「穴の専用モデルは消して」で外した（古い記録が残っていてもページに出さない）
        if a_ and r.get("state") == "skip": ana_owner[f"{r['jcd']}-{r['rno']}"] = a_
    for r in ((live or {}).get("races") or []):
        for k in PAGE_DROP: r.pop(k, None)
        if PAGE_SLIM >= 1:
            r.pop("datacheck", None); r.pop("venue_traits", None)
        if PAGE_SLIM >= 2 and r.get("state") != "bet":
            r.pop("explain", None)
    out["live"] = live
    try:  # 今日のレース分の重さの内訳（ログ用）
        _ks = {}
        for r in ((live or {}).get("races") or []):
            for k, v in r.items(): _ks[k] = _ks.get(k, 0) + len(json.dumps(v, ensure_ascii=False, default=str).encode())
        print("page_size live", round(len(json.dumps(live, ensure_ascii=False, default=str).encode()) / 1e6, 2), "MB",
              {k: round(v / 1e6, 3) for k, v in sorted(_ks.items(), key=lambda kv: -kv[1])[:12]})
    except Exception as e:
        print("WARN page_size live", e)
    rec = json.load(open(f"{W}/live_record.json")) if os.path.exists(f"{W}/live_record.json") else dict(races=[], summary=None)
    det_out = pred_details(rec.get("races") or [])
    # 履歴の全レースはページに埋め込まない（2026-12-06。日ごとに増え続け、1年で百数十MBになって iPhone の Safari が落ちる・公開の上限も超えるため）。
    # ページには「日ごとの件数（index）」と新しい HIST_INLINE_DAYS 日分の行だけを入れ、それより前の日の行は hist/日付.json に分けて、日の欄を開いたときに読む。
    # 行の中身・件数の数え方は変えない（ページ側の数え方と同じ：結果あり＝result が空でない、的中＝result が combos に入っている）
    races_all = rec.get("races") or []
    for x in races_all: x.pop("ana15", None)  # 穴専用15点（2026-12-13 に外した）の古い記録はページ・履歴のファイルに入れない
    by_day = {}
    for x in races_all:
        by_day.setdefault(x.get("day"), []).append(x)
    def _cnt(xs):
        done = [x for x in xs if x.get("result")]
        return [len(xs), len(done), sum(1 for x in done if x["result"] in (x.get("combos") or []))]
    def _yen(xs):
        # その日の結果が出たレースの、使った額と戻った額（実際の配分。数え方は reconcile.py の roi_stake と同じ）。成績カレンダー用（2027-01）
        inv = ret = 0
        for x in xs:
            cs = x.get("combos") or []
            if not x.get("result"): continue
            st = x.get("stakes"); st = st if st and len(st) == len(cs) else [100] * len(cs)
            inv += sum(st)
            if x["result"] in cs: ret += st[cs.index(x["result"])] / 100 * (x.get("tri_pay") or 0)
        return [round(inv), round(ret)]
    hist_days = {}
    for day, xs in by_day.items():
        if not day: continue
        _b = [x for x in xs if x.get("state") == "bet"]
        hist_days[day] = dict(b=_cnt(_b) + _yen(_b),
                              s=_cnt([x for x in xs if x.get("state") == "skip" and x.get("combos")]))
    inline = set(sorted(hist_days)[-HIST_INLINE_DAYS:]) if HIST_INLINE_DAYS > 0 else set()  # [-0:] は全部になるので 0 は空に
    # 回収重視の試し記録（trial）は持ち主だけが見る（2026-12-06 ユーザーの選択）。ページには入れず site/owner/trial.json に分ける。
    # site/owner/ の下は鍵つきのサイト（worker）が持ち主にしか返さない
    rec_page = {k: v for k, v in rec.items() if k not in ("races", "trial", "tansho75")}
    # ページ（と hist/日付.json）には、画面が読まない並行記録の項目を入れない（2026-12-13 ユーザーの選択「軽くして」）。
    # 4MB の上限を超えて公開が止まったため。記録そのもの（work/live_record.json）・予想・成績の数え方は変えない
    rows_page = [{k: v for k, v in x.items() if k not in PAGE_DROP} for x in races_all]
    by_day_page = {}
    for x in rows_page:
        by_day_page.setdefault(x.get("day"), []).append(x)
    try:  # チケットで見せる、全部の賭け式の結果と払戻（表示だけ。読めなくても公開は続ける。2027-01-01）
        import payouts
        print("payouts", payouts.attach(by_day_page))
    except Exception as e:
        print("WARN payouts", e)
    rec_page["races"] = [x for x in rows_page if x.get("day") in inline]
    rec_page["days"] = hist_days
    out["live_record"] = rec_page
    out["video"] = json.load(open(f"{W}/live_video.json")) if os.path.exists(f"{W}/live_video.json") else None
    out["versions"] = json.load(open(f"{W}/versions.json"))
    _v = str(((cfg.get("switch") or {}).get("set") or {}).get("version") or cfg.get("version"))   # 2026-12-24 直し：切り替えごとの版の番号で載せる（今の版の番号で前の切り替えの説明が載らないように）
    if cfg.get("_switched") and not any(v.get("version") == _v for v in out["versions"]):
        out["versions"].append(dict(version=_v, date=cfg["_switched"],
                                    note="3連単13点の確率を、今の確率に改良形と連鎖の補正をかけて混ぜた形に変更。金額は確率の5乗に比例し、1レースの合計を予算（3,600円）に収める。基準は1日約18Rになる線。2026年1〜10月18日の検証で的中81.8%・回収88.3%（変更前は的中80.6%・回収85.1%）"))
    _v = str(((cfg.get("switch2") or {}).get("set") or {}).get("version") or cfg.get("version"))   # 2026-12-24 直し：切り替えごとの版の番号で載せる（今の版の番号で前の切り替えの説明が載らないように）
    if cfg.get("_switched2") and not any(v.get("version") == _v for v in out["versions"]):
        out["versions"].append(dict(version=_v, date=cfg["_switched2"],
                                    note="3連単13点の確率を、今までの混ぜた形と別の独立したモデル（Trio20）の確率を半々で混ぜた形に変更（20R版）。基準は1日約20Rになる線、金額は確率の6乗に比例し1レース3,600円。Trio20が出せないレースは今までの形のまま。2026年1〜10月18日の検証で1日20.0R・的中81.8%・回収88.9%（変更前は17.99R・81.7%・88.2%）。12月15〜20日の実記録では1日21.8R・的中91.6%・回収94.7%（本番は19.2R・90.4%・88.0%）"))
    _v = str(((cfg.get("switch3") or {}).get("set") or {}).get("version") or cfg.get("version"))   # 2026-12-24 直し：切り替えごとの版の番号で載せる（今の版の番号で前の切り替えの説明が載らないように）
    if cfg.get("_switched3") and not any(v.get("version") == _v for v in out["versions"]):
        out["versions"].append(dict(version=_v, date=cfg["_switched3"],
                                    note="3連単13点の確率を、5つの予想（連鎖・改良形・土台の2つのモデル・Trio20・過去の着差の補正 Margin13）を2025年のデータで決めた重みで合わせた形に変更（全部入りの25R線）。基準は1日約25Rになる線で、風が強いレースも自信度で判断。金額は確率の6乗に比例し1レース3,600円。Trio20が出せないレースは今までの混ぜた形で基準75.3%・5乗。2026年1〜10月18日の検証で1日25.7R・的中81.0%・回収88.4%（同じ期間の20R版は20.2R・81.8%・89.0%）。12月22〜23日の実記録では65R・的中92.3%・回収108.9%（本番の20R版は50R・92.0%・107.4%）"))
    _s4 = cfg.get("switch4") or {}; _v = str((_s4.get("set") or {}).get("version") or cfg.get("version"))
    if cfg.get("_switched4") and not any(v.get("version") == _v for v in out["versions"]):
        out["versions"].append(dict(version=_v, date=cfg["_switched4"], note=_s4.get("version_note") or ""))
    out["filter_study"] = json.load(open(f"{W}/filter_study.json")) if os.path.exists(f"{W}/filter_study.json") else None
    out["slim"] = PAGE_SLIM
    out["built"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%Y-%m-%d %H:%M")
    try:  # ページの重さの内訳（ログ用）
        print("page_size", {k: round(len(json.dumps(v, ensure_ascii=False, default=str).encode()) / 1e6, 2) for k, v in out.items()})
    except Exception as e:
        print("WARN page_size", e)
    data = json.dumps(out, ensure_ascii=False, separators=(",", ":"), default=lambda o: None if o is None else (float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))
    # ページに埋め込むデータの中の < > & と行区切り文字を \\uXXXX にする（公式サイト由来の文字列で <script> が閉じられたり、HTMLとして読まれたりしないように）
    data = (data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
                .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))
    tpl = open(ROOT + "/src/site/template.html", encoding="utf-8").read()
    os.makedirs(ROOT + "/site", exist_ok=True)
    # 「AIに話す」（2027-01）。部品は押した時だけ読む別のファイル（site/ai/）。部品を写せない時や src/site/ai/OFF がある時は、ボタンを出さずに公開を続ける
    try:
        import re as _re, shutil as _sh2
        _sh2.rmtree(ROOT + "/site/ai", ignore_errors=True)
        if os.path.exists(ROOT + "/src/site/ai/OFF"): raise RuntimeError("OFF")
        _sh2.copytree(ROOT + "/src/site/ai", ROOT + "/site/ai")
        if not os.path.getsize(ROOT + "/site/ai/ai.js"): raise RuntimeError("ai.js が空")
    except Exception as e:
        print("「AIに話す」は出しません（サイトの公開は続けます）:", e)
        tpl = _re.sub(r"<!--AI-->.*?<!--/AI-->", "", tpl, flags=_re.S)
    open(ROOT + "/site/index.html", "w", encoding="utf-8").write(with_csp(tpl.replace("__DATA__", data)))
    json.dump({"built": out["built"]}, open(ROOT + "/site/stamp.json", "w"))
    # 通知用の小さな一覧（鍵つきのサイトが「おすすめが出た」「締切10分前」を知らせるのに読む。予想の中身は変えない。2026-12-04）
    try:
        pl = dict(built=out["built"], day=(live or {}).get("day"), races=[
            dict(jcd=int(r["jcd"]), rno=int(r["rno"]), venue=r.get("venue"), deadline=r.get("deadline"), state=r.get("state"),
                 pick=bool(r.get("pick")), n=len(r.get("tickets") or []))
            for r in ((live or {}).get("races") or []) if r.get("deadline")])
        json.dump(pl, open(ROOT + "/site/push.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"), default=str)
    except Exception as e:
        print("WARN push.json", e)
    # 履歴で「予想を見る」を押したときに読む、その時の予想の全文（理由・買い目ごとの理由・オッズ）。日付ごとに1ファイル
    import shutil as _sh
    if os.path.isdir(ROOT + "/site/detail"): _sh.rmtree(ROOT + "/site/detail")
    os.makedirs(ROOT + "/site/detail", exist_ok=True)
    for day, m in det_out.items():
        json.dump(m, open(f"{ROOT}/site/detail/{day}.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))  # 開いたままのページが新しい版に気づくための目印
    # 履歴の日ごとの行（ページに埋め込まない古い日の分も含めて全日）。履歴で日の欄を開いたとき・「予想を見る」のリンクから来たときに読む（2026-12-06）
    if os.path.isdir(ROOT + "/site/hist"): _sh.rmtree(ROOT + "/site/hist")
    os.makedirs(ROOT + "/site/hist", exist_ok=True)
    for day, xs in by_day_page.items():
        if not day: continue
        json.dump(xs, open(f"{ROOT}/site/hist/{day}.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"),
                  default=lambda o: None if o is None else (float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))
    if os.path.isdir(ROOT + "/site/owner"): _sh.rmtree(ROOT + "/site/owner")
    if ana_owner:
        os.makedirs(ROOT + "/site/owner", exist_ok=True)
        json.dump(ana_owner, open(f"{ROOT}/site/owner/ana.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"), default=float)
    if rec.get("trial"):
        os.makedirs(ROOT + "/site/owner", exist_ok=True)
        json.dump(rec["trial"], open(f"{ROOT}/site/owner/trial.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"),
                  default=lambda o: None if o is None else (float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))
    import shutil
    faq = open(ROOT + "/src/site/faq.html", encoding="utf-8").read()  # よくある質問（静的なページ）
    open(ROOT + "/site/faq.html", "w", encoding="utf-8").write(with_csp(faq))
    terms = open(ROOT + "/src/site/terms.html", encoding="utf-8").read()  # 利用規約・ご利用上の注意（静的なページ）
    open(ROOT + "/site/terms.html", "w", encoding="utf-8").write(with_csp(terms))
    shutil.copytree(ROOT + "/src/site/videos", ROOT + "/site/videos", dirs_exist_ok=True)  # 使い方の説明動画（基礎＋機能別）と表紙
    for f in ("apple-touch-icon.png", "icon-192.png", "icon-512.png", "favicon.png", "manifest.webmanifest", "menu_live.svg"):  # ホーム画面のアイコンと名前
        shutil.copy(ROOT + "/src/site/" + f, ROOT + "/site/" + f)
    print("ok", len(data))

if __name__ == "__main__":
    main()
