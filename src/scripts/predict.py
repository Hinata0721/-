import re
import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""Live predictions for a given day (default: today JST).

Uses only: today's official 番組表 (B file), official 直前情報 (展示タイム/展示ST/部品交換/水面気象),
official 3連単オッズ (for the simulator), and history up to yesterday.
Races past their 締切 are never predicted.
"""
import datetime as dt, json, math, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, ROOT + "/src/scripts")
import features, parse, tide as tide_mod, jma
import features as _F
FEATS = getattr(_F, json.load(open(ROOT + '/work/engine_config.json')).get('feats', 'FEATS_V2'))
from model import combo_probs, PERMS
from scrape_official import fetch, parse_beforeinfo, parse_odds3t, parse_racelist, parse_odds_simple, parse_pointrank
import scrape_official as _SO
import select2 as _S2
import explain as _EX
try:
    S2CFG = _S2.load(ROOT)
except Exception:
    S2CFG = None

W = ROOT + "/work"
# 締切までこの分数以内のレースだけ公式ページ（直前情報・出走表・オッズ）を取りに行く。
# 展示は締切の約15〜25分前に出るので、それより先のレースは取っても予想できない。取得を減らして更新を速くするため（2026-12-02）
NEAR_MIN = int(os.environ.get("PREDICT_NEAR_MIN", "35"))
# 公式サイトへの負担を抑える取り方（2026-12-03。公式の利用規約が「大量のアクセス」を禁じているため）
# - 直前情報：締切 BI_LEAD 分前（既定30分）から、展示・水面気象がそろうまで毎回取る。そろった後は BI_REFRESH 分（既定9分）たつまで取り直さない
# - 出走表：レースごとに1日1回。得点率：場ごとに1日1回（取れた結果を work/fetch_state.json に残して次の回で使う）
# - オッズ（4種類）：その回に直前情報を取り直して展示がそろっていたレースだけ（展示が出るまではオッズを使わない）
BI_LEAD = int(os.environ.get("PREDICT_BI_LEAD", "30"))
BI_REFRESH = int(os.environ.get("PREDICT_BI_REFRESH", "9"))
STATE_FN = os.environ.get("PREDICT_STATE", W + "/fetch_state.json")

def _lanes(d):
    """JSON で文字になった艇番のキーを数に戻す。"""
    return {(int(k) if isinstance(k, str) and k.isdigit() else k): v for k, v in (d or {}).items()}

def load_state(day):
    try:
        st = json.load(open(STATE_FN))
        if st.get("day") != str(day): raise ValueError
    except Exception:
        st = dict(day=str(day), bi={}, rl={}, pr={}, odds={})
    for k, v in st["bi"].items():
        if v.get("info"):
            v["info"]["boats"] = _lanes(v["info"].get("boats")); v["info"]["st"] = _lanes(v["info"].get("st"))
    for k, v in st["rl"].items():
        v[0] = _lanes(v[0])
    return st
CFG = json.load(open(f"{W}/engine_config.json"))
_MIXM = None   # 混ぜた形の重み（必要になった時に1回だけ読む）
_LABM = None   # PCで作った2つの形のモデル（lab/models。並行記録だけに使う）
# 展示タイムがまだ出ていない（または公式に出なかった）レース用の「展示なしの予想」（2026-12-02）。
# work/win_model_noex.txt：本番と同じ学習範囲・作り方で、展示タイム（4項目）と風・波を除いて学習（src/scripts/fallback_study.py）。
# 過去の検証：基準を超えたレースは最終テスト（2026-01〜11）1,992R・的中81.1%だが、実際に展示が出なかったレースでは16R・75%。
# そのため参考予想としてだけ出し、おすすめにはしない（展示が出たら本番の予想に切り替わる）。
NOEX_REMOVED = ["ex_time", "ex_rank", "ex_diff", "ex_dev", "wind", "wave"]
NOEX_FILE = f"{W}/win_model_noex.txt"
try:
    NOEX = json.load(open(f"{W}/fallback_study.json"))["noex"]
except Exception:
    NOEX = None
JST = dt.timezone(dt.timedelta(hours=9))
VENUES = {1:'桐生',2:'戸田',3:'江戸川',4:'平和島',5:'多摩川',6:'浜名湖',7:'蒲郡',8:'常滑',9:'津',10:'三国',11:'びわこ',12:'住之江',13:'尼崎',14:'鳴門',15:'丸亀',16:'児島',17:'宮島',18:'徳山',19:'下関',20:'若松',21:'芦屋',22:'福岡',23:'唐津',24:'大村'}

def now_jst():
    return dt.datetime.now(JST)

import time as _time
_T0 = _time.time()
def _t(label):
    """所要時間の記録（更新を速くするための調査用。ログに出すだけ）"""
    print(f"[time] {_time.time() - _T0:6.1f}s {label}", flush=True)

def get_b(day):
    fn = ROOT + f"/raw/B/b{day:%y%m%d}.lzh"
    if not os.path.exists(fn):
        subprocess.run(["curl", "-s", "-f", "-o", fn, f"https://www1.mbrace.or.jp/od2/B/{day:%Y%m}/b{day:%y%m%d}.lzh"])
    return parse.parse_b(fn)

def reasons_for(row, role):
    r = []
    if role == "1着":
        r.append(f"{int(row.lane)}コース1着率 {row.rc_win*100:.0f}%（過去{int(row.rc_n)}走）")
    else:
        r.append(f"{int(row.lane)}コース3着内率 {row.rc_top3*100:.0f}%")
    r.append(f"全国勝率 {row.nat_win:.2f}（{int(row.nat_win_rank)}位）")
    if pd.notna(row.ex_time): r.append(f"展示タイム {row.ex_time:.2f}（{int(row.ex_rank)}位）")
    r.append(f"モーター2連率 {row.motor_2:.1f}%（{int(row.motor_2_rank)}位）")
    if row.loc_win > 0:
        r.append(f"当地勝率 {row.loc_win:.2f}")
    return r

def swap_rule(c18, p18, odds):
    """④ 入替ルール（評価前に固定）：12点のうち確率の低い4点（9〜12位）を外す候補、13〜18位を入れる候補とする。
    期待値（確率×予想時点オッズ）の高い入れる候補と低い外す候補から順に組にし、入れる側の確率が外す側の0.85倍以上かつ
    期待値が1.2倍以上なら入れ替える。1レース最大2点。18点のどれかのオッズがなければ入れ替えない。返り値：入替後の12点。"""
    if not odds or not all(odds.get(c) for c in c18): return c18[:12]
    ev = {c: p * odds[c] for c, p in zip(c18, p18)}; pr = dict(zip(c18, p18))
    outs = sorted(c18[8:12], key=lambda c: ev[c]); ins = sorted(c18[12:18], key=lambda c: -ev[c])
    res = list(c18[:12]); n = 0
    for o_, i_ in zip(outs, ins):
        if n >= 2: break
        if pr[i_] >= 0.85 * pr[o_] and ev[i_] >= 1.2 * ev[o_]:
            res[res.index(o_)] = i_; n += 1
    return res

def stake_amounts(tix, mode, budget):
    """買い目ごとの金額（100円単位・最低100円）。prob5fit＝確率の5乗・合計を予算に収める（2026-12-09〜）／prob2＝確率の2乗に比例（2026-12-04〜）／inv_odds＝払戻をそろえる（オッズが欠けたら確率比例）
    ／prob＝確率比例／equal＝均等。サイトの stakes()（template.html）と同じ計算"""
    allodds = all(t.get("odds") for t in tix)
    if mode in ("prob5fit", "prob6fit"):
        # 2026-12-09〜：確率の5乗に比例（2026-12-22〜 20R版は6乗）。全部に100円を配り、残りを5乗（6乗）の重みで100円単位に分ける（端数は大きい順）。合計はちょうど予算
        n = len(tix); rest = int(budget // 100) - n
        if rest <= 0: return [100] * n
        kx = 6 if mode == "prob6fit" else 5
        w = [t["prob"] ** kx for t in tix]; tot = sum(w) or 1.0
        x = [rest * v / tot for v in w]; b = [math.floor(v) for v in x]
        left = rest - sum(b); rem = sorted(range(n), key=lambda i: (-round(x[i] - b[i], 9), i))
        for i in rem[:left]: b[i] += 1
        return [100 * (1 + v) for v in b]
    if mode == "equal": w = [1.0 for t in tix]
    elif mode == "prob2": w = [t["prob"] ** 2 for t in tix]
    elif mode == "inv_odds" and allodds: w = [1 / t["odds"] for t in tix]
    else: w = [t["prob"] for t in tix]
    tot = sum(w) or 1.0
    return [int(max(100, math.floor(budget * x / tot / 100 + 0.5) * 100)) for x in w]   # JS の Math.round と同じ丸め

_ANA = None
def ana_scores(C, rows, wind):
    """穴の参考の目の並べ方（表示だけ）。120通りの点数を返す。補正が使えない時は log C"""
    global _ANA
    lc = np.log(np.clip(C, 1e-9, 1))
    try:
        if _ANA is None:
            _ANA = json.load(open(f"{W}/ana_model.json", encoding="utf-8"))
        a = _ANA
        if not a.get("first"): return lc
        nf = len(a["feats"]); k = len(a["first"])   # 項目数＋枠5＋風×枠5（2026-12-07：k を定義し忘れて補正なしの並びになっていたのを直す）
        X = np.zeros((6, k))
        for l in range(1, 7):
            r = rows.get(l)
            for j, (c, sd) in enumerate(zip(a["feats"], a["sd"])):
                v = r.get(c) if r is not None else None
                X[l - 1, j] = 0.0 if v is None or pd.isna(v) else float(v) / sd
            if l >= 2:
                X[l - 1, nf + l - 2] = 1.0
                X[l - 1, nf + 5 + l - 2] = float(wind or 0) / 4.0
        u1, u2, u3 = X @ np.array(a["first"]), X @ np.array(a["second"]), X @ np.array(a["third"])
        return a["alpha"] * lc + u1[PERMS[:, 0]] + u2[PERMS[:, 1]] + u3[PERMS[:, 2]]
    except Exception as e_:
        print("WARN ana_model", e_); _ANA = {"first": None}
        return lc

def run(day=None, now=None):
    if now is None and os.environ.get("PREDICT_AT"):   # 確認用（predict-test）：過去の時刻として動かす
        now = dt.datetime.fromisoformat(os.environ["PREDICT_AT"])
    now = now or now_jst()
    day = day or now.date()
    import engine_switch as _ESW
    _ESW.apply(CFG, day)   # 2026-12-09〜 混ぜた形（連鎖＋改良形）・確率の5乗・1R 3,600円に収める（engine_config の switch）
    races_b, boats_b = get_b(day)
    br_today = pd.DataFrame(races_b); bb_today = pd.DataFrame(boats_b)
    if br_today.empty:
        return dict(generated=now.isoformat(), day=str(day), races=[], note="本日の番組表が取得できません")
    br_today["date"] = pd.to_datetime(br_today["date"]); bb_today["date"] = pd.to_datetime(bb_today["date"])

    def status(x):
        h, m = map(int, x["deadline"].split(":"))
        dl = dt.datetime.combine(day, dt.time(h, m), JST)
        return "closed" if now >= dl else "open"
    br_today["status"] = br_today.apply(status, axis=1)
    open_races = br_today[br_today.status == "open"]
    def _near(x):
        h, m = map(int, x["deadline"].split(":"))
        return dt.datetime.combine(day, dt.time(h, m), JST) <= now + dt.timedelta(minutes=NEAR_MIN)
    near_races = open_races[open_races.apply(_near, axis=1)] if len(open_races) else open_races
    near_set = {(int(x.jcd), int(x.rno)) for _, x in near_races.iterrows()}

    bi_fail = set()   # 直前情報のページを取れなかったレース（この回）
    STATE = load_state(day)
    sk = lambda k: f"{k[0]}-{k[1]}"
    def _lead(x):
        h, m = map(int, x["deadline"].split(":"))
        return (dt.datetime.combine(day, dt.time(h, m), JST) - now).total_seconds() / 60
    def get_bi(x):
        html = fetch("beforeinfo", f"{day:%Y%m%d}", int(x.jcd), int(x.rno), use_cache=False)
        info = parse_beforeinfo(html) if html else None
        if info is not None and not info.get("boats"):
            # ページは読めたが出走艇の表が読み取れない：取得失敗として扱う（「展示が出ていない」とは決めない）
            print(f"[fetch-fail] beforeinfo jcd={int(x.jcd)} R{int(x.rno)} 出走艇の表を読み取れない", flush=True)
            _SO.FETCH_LOG.append(dict(kind="beforeinfo", jcd=int(x.jcd), rno=int(x.rno), ok=False, tries=0, reason="出走艇の表を読み取れない"))
            info = None
        if info is None:
            bi_fail.add((int(x.jcd), int(x.rno)))
        if info is not None:
            info["fetched"] = now_jst().strftime("%H:%M")
            m_ = re.search(r'class="heading2_title([^"]*)"', html)
            cl = m_.group(1) if m_ else ""
            info["grade"] = "SG" if "is-SG" in cl else "G1" if ("is-G1" in cl or "is-PG1" in cl) else "G2" if "is-G2" in cl else "G3" if "is-G3" in cl else "一般"
        return (int(x.jcd), int(x.rno)), info
    hd = f"{day:%Y%m%d}"
    def get_rl(key):
        html = fetch("racelist", hd, key[0], key[1], use_cache=False)
        return key, ((parse_racelist(html) if html else None), now_jst().strftime("%H:%M"))
    open_keys = sorted(near_set)  # 出走表・得点率も締切の近いレース（その場）だけ
    _ord = {(int(x.jcd), int(x.rno)): x.deadline for _, x in near_races.iterrows()}
    rl_keys = sorted([k for k in open_keys if sk(k) not in STATE["rl"]], key=lambda k: (_ord[k], k))  # 出走表はレースごとに1日1回
    def get_pr(jcd):
        html = fetch("pointrank", hd, jcd, 0, use_cache=False)
        v = parse_pointrank(html) if html else None
        if v == {} and "heading2_title" not in html: v = None  # 開催ページとして読めていない時は「掲載なし」と決めない
        return jcd, (v, now_jst().strftime("%H:%M"))
    # 公式ページは1ページ8〜10秒かかる（GitHub の実行環境から）。待ち時間が重なるよう少しだけ同時に取る（3本まで）。
    # 2026-12-03：公式の利用規約（大量のアクセスの禁止）に合わせ、同時32本→12本→3本に。アクセスの開始は3秒以上あける（scrape_official）
    EX = ThreadPoolExecutor(int(os.environ.get("PREDICT_WORKERS", "3")))
    # 公式サイトへのアクセスは scrape_official が3秒以上あけて1件ずつ始める。締切の早いレースの直前情報から先に取る
    # 得点率は、その開催の公式ページに掲載がないと分かった場はその日のうちは取りに行かない（掲載なしは日中変わらないため。2026-12-02）
    PR_ABSENT_FN = f"{W}/pointrank_absent.json"
    try:
        pr_absent = json.load(open(PR_ABSENT_FN))
        pr_absent = set(pr_absent.get(str(day), [])) if isinstance(pr_absent, dict) else set()
    except Exception:
        pr_absent = set()
    # 直前情報を取るレース：締切 BI_LEAD 分前から。展示・水面気象がそろっていて、取ってから BI_REFRESH 分たっていなければ前回の結果を使う
    bi_cached = {}   # 前回までの取得結果を使ったレース → 取得時刻
    bi_targets = []
    for _, x in near_races.sort_values(["deadline", "jcd", "rno"]).iterrows():
        k = (int(x.jcd), int(x.rno)); c = STATE["bi"].get(sk(k))
        if c and c.get("full") and _time.time() - c["t"] < BI_REFRESH * 60:
            continue
        if _lead(x) <= BI_LEAD: bi_targets.append(x)
    bi = dict(EX.map(get_bi, bi_targets))
    pr_jobs = [j for j in sorted({k[0] for k in open_keys}) if j not in pr_absent and str(j) not in STATE["pr"]]
    f_rl = {k: EX.submit(get_rl, k) for k in rl_keys}
    f_pr = {j: EX.submit(get_pr, j) for j in pr_jobs}
    if bi_fail and not _SO.REFUSED["state"] == "stopped":
        # 取れなかったレースは、少し待ってこの回のうちにもう一度だけ取り直す（公式側の一時的な拒否・混雑に備えて。2026-12-02）
        _time.sleep(int(os.environ.get("PREDICT_REFETCH_WAIT", "30")))
        again = [x for x in bi_targets if (int(x.jcd), int(x.rno)) in bi_fail]
        bi_fail.clear()
        bi.update(dict(EX.map(get_bi, again)))
        print(f"[refetch] 直前情報を取り直し {len(again)}R → まだ取れない {len(bi_fail)}R", flush=True)
    bi_fresh_full = set()
    for k, info in list(bi.items()):
        if info is not None:
            full_ = all((info.get("boats") or {}).get(l, {}).get("ex_time") is not None for l in range(1, 7)) \
                and (info.get("weather") or {}).get("wind") is not None and (info.get("weather") or {}).get("wave") is not None
            STATE["bi"][sk(k)] = dict(info=info, t=_time.time(), full=full_)
            if full_: bi_fresh_full.add(k)
    for k in near_set:
        c = STATE["bi"].get(sk(k))
        if bi.get(k) is None and c and c.get("info"):
            # 今回取らなかった・取れなかったレースは、前回取れた結果を使う（取れなかったのを「展示なし」とは扱わない）
            if k in bi_fail and not c.get("full"): continue
            bi[k] = c["info"]; bi_cached[k] = c["info"].get("fetched"); bi_fail.discard(k)
    print(f"[bi] 直前情報 取得 {len(bi_targets)}R（そろった {len(bi_fresh_full)}R）・前回の結果を使用 {len(bi_cached)}R・取れない {len(bi_fail)}R", flush=True)
    _t(f"直前情報 {len(bi)}R")

    # 締切前のすべてのレースの特徴量を作る。展示タイムが6艇そろったレースは本番のモデル、
    # そろわないレース（締切の遠いレース・展示がまだ出ていない／出なかったレース）は展示なしの予想（参考）を出す（2026-12-02）
    use_noex = os.path.exists(NOEX_FILE) and os.environ.get("PREDICT_NOEX", "1") == "1"
    live_kb, live_kr = [], []
    for _, x in open_races.iterrows():
        jcd, rno = int(x.jcd), int(x.rno)
        info = bi.get((jcd, rno))
        ext = [((info or {}).get("boats") or {}).get(l, {}).get("ex_time") for l in range(1, 7)]
        wx_ = (info or {}).get("weather") or {}
        full = all(e is not None for e in ext) and wx_.get("wind") is not None and wx_.get("wave") is not None
        if not full and not use_noex: continue
        for _, b in bb_today[(bb_today.jcd == jcd) & (bb_today.rno == rno)].iterrows():
            live_kb.append(dict(date=pd.Timestamp(day), jcd=jcd, rno=rno, finish=None, finish_raw=None, lane=b.lane,
                                toban=b.toban, motor_no=b.motor, boat_no=b.boat, ex_time=info["boats"][b.lane]["ex_time"] if full else np.nan,
                                course=None, st_race=None))
        w = (info or {}).get("weather", {}) if full else {}
        live_kr.append(dict(date=pd.Timestamp(day), jcd=jcd, rno=rno, race_name=x.b_race_name or "", weather="", wind_dir="",
                            wind=w.get("wind") or 0, wave=w.get("wave") or 0, tri=None, tri_pay=None, tri_pop=None,
                            trio=None, trio_pay=None, exa=None, exa_pay=None))
    results = []
    preds = {}
    contribs = {}
    mixx = {}        # 理由の表示用：混ぜた形の中の LightGBM の寄与と、2つのモデルの1着確率（予想・判定・金額には使わない）
    kim_st = None    # 理由の表示用：選手のコース別の1着と決まり手
    old_preds = {}   # 混ぜた形が本番のとき：今までのモデル（LightGBM＋Plackett-Luce）の予想。裏で並べて記録する（2026-12-04）
    engines = {}     # レースごとに本番の予想に使った形（mix／lgb）
    rec_tr = None    # 3連単の改良形の並行記録（rec_v3）用の、今節の機力・進入の傾向
    chain_hs = None  # 3連単の連鎖モデルの並行記録（chain_v1）用の、選手ごとのF持ち・直近ST
    lab_out = {}     # PCで作った2つの形の並行記録（lab/labmodel.py）
    if live_kb:
        kr, kb, br, bb = features.load()
        _t("過去データ読み込み")
        dts = pd.Timestamp(day)
        kr, kb, br, bb = kr[kr.date < dts], kb[kb.date < dts], br[br.date < dts], bb[bb.date < dts]  # history strictly before the day
        kb_hist, bb_hist = kb, bb   # 混ぜた形の強さの点数（レーティング）用：その日より前の全レース
        try:   # 理由の表示用（explain.py）：今日の選手のコース別の出走数と1着の決まり手。予想には使わない
            kim_st = _EX.kimarite_stats(kr, kb, pd.to_numeric(bb_today.toban, errors="coerce").dropna().astype(int).unique().tolist())
            _t("理由用の決まり手")
        except Exception as e_:
            print("WARN kimarite_stats", e_, flush=True)
        try:
            import rec_v3 as _R3
            _bi_today = {tuple(int(v) for v in k_.split("-")): v_.get("info") for k_, v_ in STATE["bi"].items() if v_.get("info")}
            rec_tr = _R3.trend(kb_hist, dts, bb_today, _bi_today)
            _t("改良形の記録用の特徴")
        except Exception as e_:
            print("WARN rec_v3 trend", e_, flush=True)
        try:   # 3連単の連鎖モデルの並行記録（chain_v1）用：選手ごとのF持ち・事故率・直近10走のST（前日まで）
            import chain_v1 as _CH
            chain_hs = _CH.hist(kb_hist, dts, pd.to_numeric(bb_today.toban, errors="coerce").dropna().astype(int).unique().tolist())
            _t("連鎖モデルの記録用の特徴")
        except Exception as e_:
            print("WARN chain_v1 hist", e_, flush=True)
        kb = pd.concat([kb, pd.DataFrame(live_kb)], ignore_index=True)
        kr = pd.concat([kr, pd.DataFrame(live_kr)], ignore_index=True)
        br = pd.concat([br, br_today.drop(columns="status")], ignore_index=True)
        bb = pd.concat([bb, bb_today], ignore_index=True)
        bb = bb[bb.date >= pd.Timestamp(day) - pd.Timedelta(days=1)]  # only need today's boats as rows
        df = features.build((kr, kb, br, bb))
        _t("特徴量の計算")
        df = df[df.date == pd.Timestamp(day)]
        df = df[df.groupby(["jcd", "rno"])["lane"].transform("size") == 6].sort_values(["jcd", "rno", "lane"])
        if len(df):
            exn = df.groupby(["jcd", "rno"])["ex_time"].transform("count")
            for kind_, part in (("main", df[exn == 6]), ("noex", df[exn < 6])):
                if not len(part): continue
                if kind_ == "main":
                    m = lgb.Booster(model_file=f"{W}/{CFG.get('model_file', 'win_model.txt')}"); fs_ = FEATS
                else:
                    m = lgb.Booster(model_file=NOEX_FILE); fs_ = [f for f in FEATS if f not in NOEX_REMOVED]
                P = m.predict(part[fs_]).reshape(-1, 6); P = P / P.sum(1, keepdims=True)
                C = combo_probs(P, CFG["a"], CFG["b"])
                # 各艇の確率への項目ごとの寄与（理由の表示用。explain.py）。失敗しても予想は続ける
                try:
                    SH = np.asarray(m.predict(part[fs_], pred_contrib=True)).reshape(-1, 6, len(fs_) + 1)
                except Exception as e_:
                    print("WARN contrib", e_); SH = None
                eng_, Pm, Cm = "lgb", P, C
                if kind_ == "main" and CFG.get("engine") == "mix":
                    # 本番：混ぜた形（src/scripts/mixmodel.py）。計算できなかった時は今までのモデルとレース選び（select2）で出す
                    try:
                        import mixmodel as _MX
                        global _MIXM
                        if _MIXM is None: _MIXM = _MX.load()
                        rst = _MX.rating_state(kb_hist, bb_hist, dts)
                        dfm_ = _MX.flags(_MX.add_rating_feats(part, rst))
                        Pm, Cm = _MX.predict(dfm_, _MIXM)
                        eng_ = "mix"
                        # 理由の表示用（explain.py）：本番の確率を出したモデルの中身。失敗しても予想は続ける（ここでは確率は変えない）
                        try:
                            _pp = _MX.predict(dfm_, _MIXM, parts=True)[2]
                            _fx = list(_MIXM["gb"][0]["fx"])
                            _shs = [np.asarray(g_["win"].predict(dfm_[_fx], pred_contrib=True)) for g_ in _MIXM["gb"] if list(g_["fx"]) == _fx]
                            _msh = np.mean(_shs, 0).reshape(-1, 6, len(_fx) + 1)
                            for _n in range(len(dfm_) // 6):
                                _gg = dfm_.iloc[_n * 6:(_n + 1) * 6]
                                mixx[(int(_gg.jcd.iloc[0]), int(_gg.rno.iloc[0]))] = dict(sh=_msh[_n], fs=_fx, g=_gg, nn=_pp["Wn"][_n], gbm=_pp["Wg"][_n])
                            _t("理由用の寄与（混ぜた形）")
                        except Exception as e_:
                            print("WARN mix contrib", e_, flush=True)
                        # ⑧ PCで作った2つの形の並行記録（表示・購入・本番の判定には使わない。2026-12-07 ユーザーの依頼「両方記録して」。lab/README.md）
                        # ① 3連単・買い目の数をレースごとに変える形 ② 単勝1点＋2連複2点以内。モデルは12/6までで学習し2週間固定。オッズは使わない
                        try:
                            global _LABM
                            sys.path.insert(0, ROOT + "/lab"); import labmodel as _LM
                            if _LABM is None: _LABM = _LM.load()
                            for _, lr_ in _LM.predict(dfm_, kb_hist, _LABM).iterrows():
                                lab_out[(int(lr_.jcd), int(lr_.rno))] = lr_.to_dict()
                            _t(f"PCの形 {len(lab_out)}R")
                        except Exception as e_:
                            print("WARN lab PCの形を計算できません", e_, flush=True)
                    except Exception as e_:
                        import traceback; traceback.print_exc()
                        print("WARN mix 混ぜた形を計算できないため、今までのモデルで出します", e_, flush=True)
                        Pm, Cm = P, C
                    _t(f"混ぜた形 {len(part) // 6}R（{eng_}）")
                for n, ((jcd, rno), g) in enumerate(part.groupby(["jcd", "rno"], sort=False)):
                    preds[(jcd, rno)] = (Pm[n], Cm[n], g.reset_index(drop=True), kind_)
                    old_preds[(jcd, rno)] = (P[n], C[n]); engines[(jcd, rno)] = eng_
                    contribs[(jcd, rno)] = (SH[n] if SH is not None else None, fs_)

    _t(f"モデル {len(preds)}R（展示なしの予想 {sum(1 for v in preds.values() if v[3] == 'noex')}R）")
    N = CFG["N"]; thr = CFG["thr"]
    bfile = ROOT + f"/raw/B/b{day:%y%m%d}.lzh"
    b_time = dt.datetime.fromtimestamp(os.path.getmtime(bfile), JST).strftime("%m/%d %H:%M")
    _kd = pd.to_datetime(pd.read_parquet(f"{W}/k_races.parquet", columns=["date"])["date"])
    hist_to = str(_kd[_kd < pd.Timestamp(day)].max())[:10]
    rec = {}
    try:
        rec = json.load(open(f"{W}/live_record.json")).get("summary") or {}
    except Exception:
        pass
    SRC_B = "公式ダウンロード（番組表）"; SRC_BI = "boatrace.jp 直前情報"; SRC_K = "公式ダウンロード（競走成績）"; SRC_O = "boatrace.jp 3連単オッズ"

    def ex_ready(key):
        info = bi.get(key)
        return bool(info) and all(info["boats"].get(l, {}).get("ex_time") is not None for l in range(1, 7))
    def get_odds(key):
        html = fetch("odds3t", f"{day:%Y%m%d}", key[0], key[1], use_cache=False)
        return key, ((parse_odds3t(html)[0] if html else {}), now_jst().strftime("%H:%M"))
    # オッズは、この回に直前情報を取り直して展示がそろっていたレースだけ取る（ほかは前回取ったオッズを表示に使う）
    keys = sorted([k for k in bi_fresh_full if k in near_set], key=lambda k: (_ord[k], k))
    f_odds = {k: EX.submit(get_odds, k) for k in keys}
    OTHER = ("odds3f", "odds2tf", "oddstf")
    def get_other1(key, kind):
        html = fetch(kind, hd, key[0], key[1], use_cache=False)
        return (parse_odds_simple(html) if html else None, now_jst().strftime("%H:%M"))
    # 3連単以外のオッズ（表示と記録用）は、レースごとに1回だけ取る（予想には使わないため。2026-12-03）
    f_oth = {(k, kind): EX.submit(get_other1, k, kind) for k in keys for kind in OTHER
             if kind not in (STATE["odds"].get(sk(k)) or {}).get("other", {})}
    odds_map = dict(f.result() for f in f_odds.values())
    rl_map = dict(f.result() for f in f_rl.values())
    other_map = {k: {kind: f_oth[(k, kind)].result() for kind in OTHER if (k, kind) in f_oth} for k in keys}
    pr_map = dict(f.result() for f in f_pr.values())
    # 取れた結果を残し、今回取らなかった分は前回の結果を使う
    for k, (v, at_) in rl_map.items():
        if v: STATE["rl"][sk(k)] = [v, at_]
    for k in open_keys:
        if not (rl_map.get(k) or (None,))[0] and sk(k) in STATE["rl"]: rl_map[k] = tuple(STATE["rl"][sk(k)])
    for j, (v, at_) in pr_map.items():
        if v: STATE["pr"][str(j)] = [v, at_]
    for j in {k[0] for k in open_keys}:
        if pr_map.get(j, (None,))[0] is None and str(j) in STATE["pr"]: pr_map[j] = tuple(STATE["pr"][str(j)])
    for k in keys:
        o3_, ot_ = odds_map.get(k, ({}, None))
        if o3_:
            prev_ = (STATE["odds"].get(sk(k)) or {}).get("other", {})
            STATE["odds"][sk(k)] = dict(o3=[o3_, ot_], other={**prev_, **{kd: list(v) for kd, v in other_map[k].items() if v[0]}})
    odds_shown = dict(odds_map)
    for k in near_set:
        c = STATE["odds"].get(sk(k))
        if c and not (odds_shown.get(k) or ({},))[0]:
            odds_shown[k] = tuple(c["o3"])
        if c:
            other_map.setdefault(k, {}); [other_map[k].setdefault(kd, tuple(v)) for kd, v in c.get("other", {}).items()]
    try:
        json.dump(STATE, open(STATE_FN, "w"), ensure_ascii=False, default=str)
    except Exception as e_:
        print("WARN fetch_state", e_)
    new_absent = pr_absent | {j for j, (v, _) in pr_map.items() if v == {}}
    for j in pr_absent: pr_map[j] = ({}, None)
    if new_absent != pr_absent:
        json.dump({str(day): sorted(new_absent)}, open(PR_ABSENT_FN, "w"))
    EX.shutdown(wait=True)
    _t(f"オッズ・出走表 {len(keys)}R/{len(open_keys)}R")
    # odds history (every refresh appends a snapshot)
    snap_n = {}
    try:
        for line in open(f"{W}/odds_history.jsonl", encoding="utf-8"):
            dd = json.loads(line)
            if dd.get("day") == str(day): snap_n[(dd["jcd"], dd["rno"])] = snap_n.get((dd["jcd"], dd["rno"]), 0) + 1
    except FileNotFoundError:
        pass
    with open(f"{W}/odds_history.jsonl", "a", encoding="utf-8") as f:
        for key in keys:
            o3, ot = odds_map.get(key, ({}, None))
            rec_ = dict(day=str(day), jcd=key[0], rno=key[1], at=ot, odds3t=o3,
                        other={k: (v[0] or {}).get("values") for k, v in other_map.get(key, {}).items()})
            f.write(json.dumps(rec_, ensure_ascii=False) + "\n")
            snap_n[key] = snap_n.get(key, 0) + 1

    # 過去に残らないデータの保存（以前は snapshot.py が同じページをもう一度取っていた。取得を1回にまとめて更新を速くする）
    # 形式は snapshot.py と同じ：snapshots/YYYY/MM/YYYYMMDD.jsonl.gz に、展示が出たレースを1行ずつ追記
    if keys and os.environ.get("PREDICT_SNAPSHOT", "1") == "1":
        import gzip
        snap_out = f"{ROOT}/snapshots/{day:%Y}/{day:%m}/{day:%Y%m%d}.jsonl.gz"
        os.makedirs(os.path.dirname(snap_out), exist_ok=True)
        dl_of = {(int(x.jcd), int(x.rno)): x.deadline for _, x in near_races.iterrows()}
        with gzip.open(snap_out, "at", encoding="utf-8") as f:
            for key in keys:
                b_ = {k: v for k, v in (bi.get(key) or {}).items() if k in ("boats", "st", "weather")}
                o3, _ = odds_map.get(key, ({}, None))
                rec_ = dict(at=now.strftime("%H:%M"), day=str(day), jcd=key[0], rno=key[1], deadline=dl_of.get(key),
                            beforeinfo=b_, racelist=rl_map.get(key, (None, None))[0], odds3t=o3 or None,
                            odds_other={k: v[0] for k, v in other_map.get(key, {}).items()})
                f.write(json.dumps(rec_, ensure_ascii=False, default=str) + "\n")
        print(f"snapshot {len(keys)}R → {snap_out}")

    def chk(name, ok, at, src, note="", kind="公式"):
        return dict(item=name, ok=ok, at=at, src=src, note=note, kind=kind)
    # 非公式：気象庁（潮位表・天気予報）。都府県ごとに1回だけ取得
    tide_tab = tide_mod.load()
    jma_cache = {}
    def jma_fc(jcd):
        if jcd not in jma_cache:
            jma_cache[jcd] = (jma.forecast(jcd), now_jst().strftime("%H:%M"))
        return jma_cache[jcd]
    vstat = json.load(open(f"{W}/venue_static.json"))

    _P56 = None   # 新モデル（sim56_prod）。必要になった時に1回だけ準備する
    from itertools import permutations as _pm56
    _P56S = list(_pm56(range(6), 3))   # 新モデルの120通りの並び（PERMS と同じはず。違えば使わない）
    for _, x in br_today.sort_values(["deadline", "jcd"]).iterrows():
        key = (int(x.jcd), int(x.rno))
        boats = bb_today[(bb_today.jcd == x.jcd) & (bb_today.rno == x.rno)].sort_values("lane")
        item = dict(jcd=key[0], venue=VENUES.get(key[0], str(key[0])), rno=key[1], deadline=x.deadline,
                    race_name=x.b_race_name,
                    entries=[dict(lane=int(b.lane), name=b["name"], cls=b.cls, nat_win=b.nat_win, loc_win=b.loc_win,
                                  motor_2=b.motor_2, series=b.series) for _, b in boats.iterrows()])
        if x.status == "closed":
            item["state"] = "closed"; results.append(item); continue
        info = bi.get(key)
        bt = info.get("fetched") if info else None
        ex_ok = bool(info) and all(info["boats"].get(l, {}).get("ex_time") is not None for l in range(1, 7)) \
            and all(info.get("st", {}).get(l, {}).get("st") is not None for l in range(1, 7))
        motor_zero = [int(b.lane) for _, b in boats.iterrows() if not (b.motor_2 and b.motor_2 > 0)]
        motor_ok = bool(len(boats) == 6 and not motor_zero)
        prev_any = bool(info) and any(any(v for v in info["boats"].get(l, {}).get("prev", {}).get("finish", [])) for l in range(1, 7))
        w = (info or {}).get("weather", {})
        parts_txt = "／".join(f"{l}号艇 {info['boats'][l]['parts']}" for l in range(1, 7) if info and info["boats"].get(l, {}).get("parts")) if info else ""
        rl, rlt = rl_map.get(key, (None, None))
        far = x.status != "closed" and key not in near_set
        FAR = f"締切の{NEAR_MIN}分前から取得"
        SRC_RL = "boatrace.jp 出走表"
        fl_ok = bool(rl) and all("F" in rl.get(l, {}) and rl.get(l, {}).get("avg_st") is not None for l in range(1, 7))
        r3_ok = bool(rl) and all("nat" in rl.get(l, {}) for l in range(1, 7))
        ser_cnt = sum(1 for l in range(1, 7) for v in (rl or {}).get(l, {}).get("series_raw", [[], [], [], []])[3:4] for x in v[1:] if x) if rl else 0
        pr, prt = pr_map.get(key[0], (None, None))
        pr_hit = [l for _, b in boats.iterrows() for l in [int(b.lane)] if pr and str(b.toban) in pr]
        st_info = (info or {}).get("st", {})
        tilt_ok = bool(info) and all(info["boats"].get(l, {}).get("tilt") is not None for l in range(1, 7))
        entry_txt = "".join(str(l) for l, v in sorted(st_info.items(), key=lambda kv: kv[1].get("course", 9))) if st_info else ""
        wd = w.get("wind_dir_class") or ""
        wx_ok = all(w.get(k) is not None for k in ("wind", "wave", "temp", "water"))
        o_other = other_map.get(key, {})
        def ochk(name, kind):
            v = o_other.get(kind)
            if v is None: return chk(name, None, None, SRC_O.replace("3連単", ""), "展示の取得後に取得")
            ok = bool(v[0] and v[0]["n"] > 0)
            return chk(name, ok, v[1] if ok else None, f"boatrace.jp {kind}", "" if ok else "取得できません")
        dc = [chk("出走表（級別・勝率・2連率・体重）", len(boats) == 6, b_time, SRC_B),
              chk("全国・当地の3連対率", None if far else r3_ok, rlt, SRC_RL, FAR if far else "" if r3_ok else "取得できません"),
              chk("F・L・平均ST", None if far else fl_ok, rlt, SRC_RL, FAR if far else "" if fl_ok else "取得できません"),
              chk("モーター番号・2連対率", len(boats) == 6, b_time, SRC_B, "" if motor_ok else f"{motor_zero}号艇は公式の値が0.00（新モーターでまだ実績なし）。0.00のまま予想に使います（過去の検証でこの種のレースも的中80%以上）"),
              chk("ボート番号・2連対率", bool(len(boats) == 6 and boats.boat_2.notna().all()), b_time, SRC_B),
              chk("今節成績（各レースの着順）", None if far else bool(rl), rlt, SRC_RL, FAR if far else (f"今節の着順 {ser_cnt}件" if ser_cnt else "今節はまだ出走なし") if rl else "取得できません"),
              chk("得点率", None if (far and pr is None) else True if pr_hit else "none" if pr == {} else False, prt, "boatrace.jp 得点率一覧",
                  f"{len(pr_hit)}艇分" if pr_hit else FAR if (far and pr is None) else "この開催は公式ページに得点率の掲載がありません（予想には使わない項目です）" if pr == {} else "取得できません"),
              chk("展示タイム・展示ST", None if far else ex_ok, bt, SRC_BI, FAR if far else "" if ex_ok else "公式にまだ出ていません（展示は締切の2〜25分前ごろに出ます。出るまでは展示を使わない予想を参考として出します）" if info else "公式ページを読み込めませんでした（次の更新で取り直します）"),
              chk("チルト・プロペラ", tilt_ok if info else None, bt, SRC_BI, "" if tilt_ok else ("このサイトでは未取得" if not ex_ok else "取得できません")),
              chk("スタート展示の進入・並び", bool(entry_txt) if ex_ok else None, bt, SRC_BI, f"進入 {entry_txt}" if entry_txt else "このサイトでは未取得"),
              None,  # course stats（下の IDX_RC）
              chk("場のコース別1着率", True, f"{hist_to}までの結果", SRC_K),
              chk("水面気象（風向・風速・波高・気温・水温）", wx_ok if info else None, bt, SRC_BI,
                  f"風{w.get('wind')}m・波{w.get('wave')}cm・気温{w.get('temp')}℃・水温{w.get('water')}℃" + (f"・風向コード{wd.split('is-wind')[-1]}（公式ページの風向表示の番号）" if "is-wind" in wd else "・風向は取得できません") if w.get("wind") is not None else "このサイトでは未取得"),
              chk("前走成績（着順・ST）", None if far else prev_any if not info else (True if prev_any else "none"), bt, SRC_BI, FAR if far else "" if prev_any else "公式ページに前走の記載がありません（節の初日など）" if info else "取得できません"),
              chk("部品交換", bool(info and info["boats"]), bt, SRC_BI, (parts_txt or "交換なし") if info and info["boats"] else "このサイトでは未取得"),
              None,  # odds 3t（下の IDX_O3）
              ochk("オッズ 3連複", "odds3f"), ochk("オッズ 2連単・2連複", "odds2tf"), ochk("オッズ 単勝・複勝", "oddstf"),
              chk("オッズの変化記録", (snap_n.get(key, 0) > 0) if key in odds_shown else None, None, "このサイトの記録", f"{snap_n.get(key, 0)}回取得" if key in odds_shown else "展示の取得後に記録開始"),
              chk("結果（着順・決まり手・ST・払戻）", None, None, SRC_K, "レース後、翌日に照合")]
        IDX_RC = next(i for i, d in enumerate(dc) if d is None); IDX_O3 = next(i for i, d in enumerate(dc) if d is None and i > IDX_RC)
        pkind = None
        if key in preds:
            P, C, g, pkind = preds[key]
            P_old, C_old = old_preds.get(key, (P, C)); eng = engines.get(key, "lgb")
            rc_ok = bool((g.rc_n >= 1).all())
            short = [int(r.lane) for _, r in g.iterrows() if r.rc_n < 1]
            dc[IDX_RC] = chk("選手のコース別成績（1着率・連対率・平均ST）", True, f"{hist_to}までの結果", SRC_K, "" if rc_ok else f"{short}号艇はこのコースで走った記録がまだありません（記録なしとして予想に使います。過去の検証でこの種のレースも的中80%以上）")
        else:
            P = None
            dc[IDX_RC] = chk("選手のコース別成績（1着率・連対率・平均ST）", None, f"{hist_to}までの結果", SRC_K, "予想の計算後に判定")
        odds = {}
        if key in odds_shown:
            odds, ot = odds_shown[key]
            dc[IDX_O3] = chk("オッズ 3連単", bool(odds), ot if odds else None, SRC_O, "" if odds else "取得できません")
            item["odds_fetched"] = ot if odds else None
        else:
            dc[IDX_O3] = chk("オッズ 3連単", None, None, SRC_O, "展示の取得後に取得")
        vs = vstat.get(str(key[0]), {})
        if vs.get("tide") == "あり":
            if key[0] in tide_mod.STATION:
                lv, trd = tide_mod.tide_at(tide_tab, key[0], pd.Timestamp(day), x.deadline)
                stn = tide_mod.NAMES[tide_mod.STATION[key[0]]]
                dc.append(chk("潮位（締切時刻）", lv is not None, "潮位表（年間予測）", f"気象庁 潮位表・{stn}（近隣の観測点）",
                              (f"平均より{lv:+.0f}cm・{'上げ潮' if trd > 0 else '下げ潮'}（1時間で{trd:+d}cm）" if lv is not None else "取得できません"), "非公式"))
            else:
                dc.append(chk("潮位（締切時刻）", False, None, "気象庁 潮位表", "取得できません（近い観測点なし）", "非公式"))
        else:
            dc.append(chk("潮位（締切時刻）", None, None, "気象庁 潮位表", "対象外（公式の場データで干満差なし）", "非公式"))
        fc, fct = jma_fc(key[0])
        dc.append(chk("天気予報（今日）", bool(fc), fct if fc else None, f"気象庁 天気予報・{fc['office']}" if fc else "気象庁 天気予報",
                      (f"{fc['area']}：{fc['weather']}／{fc['wind']}（{fc['reported']}発表）。公式の水面気象と同じ項目ではないため照合なし" if fc else "取得できません"), "非公式"))
        dc = [d if d is not None else chk("（未判定）", None, None, "—") for d in dc]
        item["datacheck"] = dc
        if P is None:
            item["state"] = "waiting"; results.append(item); continue
        # 見送りの理由になる「データ不足」は、取得できなかった項目だけ。モーター0.00（新モーター）とコース記録なしは
        # 公式の値・過去の記録そのもので、欠けているわけではない。本番の検証（select2：2,087R・81.8%）もこれらを含めた数字（2026-12-02）
        # 本番のモデルは予想に使う項目（展示タイム6艇・風・波）がそろった時だけ動く（そろわなければ展示前／取得失敗の参考予想）。
        # 展示STは予想に使わないので、欠けても見送りの理由にしない（表示だけ）
        missing = []
        # 2026-12-09〜 本番は混ぜた形（engine13＝mix13）：今の確率 C に改良形・連鎖の補正をかけて 0.65:0.35 で混ぜた確率 CS で13点・自信度・判定を出す。
        # 展示ありの予想（main）だけ。計算できない時は今の確率と今までの基準（prod_before）で判定する。ほかの並行記録は今までどおり C から
        CS = C; thr_use = float(CFG["thr"]); item["engine13"] = None
        if CFG.get("engine13") == "mix13" and pkind == "main":
            try:
                import mix13 as _MXL
                if rec_tr is None or chain_hs is None: raise RuntimeError("補正の材料（今節の成績）が読めません")
                _rw = {int(r.lane): r for _, r in g.iterrows()}
                _bt0 = bb_today[(bb_today.jcd.astype(int) == key[0]) & (bb_today.rno.astype(int) == key[1])]
                _tb0 = {int(l_): int(t_) for l_, t_ in zip(_bt0.lane, pd.to_numeric(_bt0.toban, errors="coerce")) if pd.notna(t_)}
                _ex0 = _CH.boat_extra(bi.get(key), _tb0, chain_hs)
                CS = np.asarray(_MXL.probs(_CH.probs(C, _rw, w.get("wind"), rec_tr, _ex0, key[0], key[1], PERMS),
                                           _R3.probs(C, _rw, w.get("wind"), rec_tr, key[0], key[1], PERMS)), float)
                item["engine13"] = "mix13"
            except Exception as e_:
                CS = C; thr_use = float((CFG.get("prod_before") or {}).get("thr") or CFG["thr"])
                item["engine13"] = "fallback"; item["engine13_error"] = str(e_)[:120]
                print("WARN mix13 本番", key, e_)
        elif CFG.get("engine13") == "mix13":
            thr_use = float((CFG.get("prod_before") or {}).get("thr") or CFG["thr"])
        # 2026-12-22〜 本番は20R版（engine_config の switch2 の prod20。2026-12-21 ユーザーの決定「切り替えて」。src/scripts/pool20.py・work/pool20.json）：
        # 上の混ぜた形の120通り CS と Trio20 の120通りを幾何平均（半々）で混ぜた確率で13点・自信度・判定。線は pool20.json の thr（0.73898）、金額は確率の6乗・3,600円。
        # Trio20 が出せない（展示・風・出走表の欠け・エラー）か、混ぜた形が使えなかったレースは今までの本番（v2.2：混ぜた形・線0.7546・5乗）のまま。
        # 切り替え前の本番（v2.2）の判定は item["prod22"] に横で記録。戻すとき：engine_config.json の "switch2" を消す
        CS_mix, thr_mix = CS, thr_use; stake_mode = CFG.get("stake", "inv_odds"); _t20p = None; _t20done = False
        if CFG.get("prod20") and pkind == "main":
            item["engine20"] = "fallback"
            if info:
                try:
                    import trio20 as _T20
                    item["trio20"], _t20p = _T20.record_with_probs(day, key[0], key[1], info)
                except Exception as e:
                    item["trio20"] = dict(error=str(e)[:120]); _t20p = None
                _t20done = True
            if item.get("engine13") == "mix13" and _t20p is not None:
                try:
                    import pool20 as _PL
                    _m20 = _PL.model()
                    CS = np.asarray(_PL.mix(CS_mix, _PL.t20_in_perms(_t20p, PERMS), float(_m20["a"])), float)
                    thr_use = float(_m20["thr"]); stake_mode = "prob%dfit" % int(_m20["k"]); item["engine20"] = "pool20"
                except Exception as e_:
                    CS, thr_use, stake_mode = CS_mix, thr_mix, CFG.get("stake", "inv_odds")
                    item["engine20_error"] = str(e_)[:120]; print("WARN pool20 本番", key, e_)
        # 2026-12-25〜 本番は全部入り13点の25R線（engine_config の switch3 の prod25。2026-12-24 ユーザーの決定「切り替えよう」。src/scripts/allin25.py・work/allin25.json）：
        # 連鎖・改良形・土台（今の確率 C）・Trio20・Margin13の120通りを重み付きに合わせた確率で13点・自信度・判定。線は allin25.json の thr（0.73709）、金額は確率の6乗・3,600円、風4m超の見送りなし。
        # Trio20 が出せないレースは v2.2 の混ぜた形の確率（CS_mix）で線 thr_fb（0.75268）・5乗・風の見送りなし（並行記録 allin25 の no_t20 と同じ）。
        # 全部入りの計算でエラーが出たレースは上の20R版の判定のまま、混ぜた形が使えないレースは今までどおり。20R版の判定は item["pool20"] に横で記録。戻すとき：engine_config.json の "switch3" を消す
        if CFG.get("prod25") and pkind == "main" and item.get("engine13") == "mix13":
            item["engine25"] = "fallback"
            try:
                import allin25 as _AL25
                _m25 = _AL25.model()
                _T25 = None
                if _t20p is not None:
                    import pool20 as _PL25
                    _T25 = _PL25.t20_in_perms(_t20p, PERMS)
                if _T25 is not None:
                    if rec_tr is None or chain_hs is None: raise RuntimeError("補正の材料（今節の成績）が読めません")
                    _rw25 = {int(r_.lane): r_ for _, r_ in g.iterrows()}
                    _bt25 = bb_today[(bb_today.jcd.astype(int) == key[0]) & (bb_today.rno.astype(int) == key[1])]
                    _tob25 = {int(l_): int(t_) for l_, t_ in zip(_bt25.lane, pd.to_numeric(_bt25.toban, errors="coerce")) if pd.notna(t_)}
                    _ex25 = _CH.boat_extra(bi.get(key), _tob25, chain_hs)
                    _pc25 = _CH.probs(C, _rw25, w.get("wind"), rec_tr, _ex25, key[0], key[1], PERMS)
                    _pr25 = _R3.probs(C, _rw25, w.get("wind"), rec_tr, key[0], key[1], PERMS)
                    _mq25 = None
                    try:
                        import margin13 as _MG25
                        _ro25 = {int(r_.lane): (int(r_.toban), int(r_.motor)) for r_ in _bt25.itertuples()}
                        _mq25 = _MG25.probs(CS_mix, _MG25.features(str(day), key[0], _ro25), PERMS)
                    except Exception as e_m:
                        item["engine25_m13"] = str(e_m)[:80]   # Margin13 が無い時は傾きなしで合わせる
                    CS = np.asarray(_AL25.combine(_pc25, _pr25, C, _T25, _mq25, CS_mix), float)
                    thr_use = float(_m25["thr"]); stake_mode = "prob%dfit" % int(_m25["k"]); item["engine25"] = "allin25"
                else:
                    CS = np.asarray(CS_mix, float) / float(np.sum(CS_mix))
                    thr_use = float(_m25["thr_fb"]); stake_mode = "prob%dfit" % int(_m25["k_fb"]); item["engine25"] = "no_t20"
            except Exception as e_:
                item["engine25"] = "fallback"; item["engine25_error"] = str(e_)[:120]; print("WARN allin25 本番", key, e_)
        # 2027-01-02〜 本番は新モデル（engine_config の switch4 の prod56。src/scripts/sim56_prod.py・work/sim56/）：
        # 上の25R線の120通り CS に、進入→スタート→着順を何千回も引いた流れのシミュレーションの確率を重み付きで合わせた確率で13点・自信度・判定。金額は新モデルが決めた配り方（stake_mode="given"＝item["stakes"] をそのまま使う）。
        # 新モデルが使えないレース（入力の欠け・エラー・時間切れ）は上の25R線の判定のまま（engine56="fallback"）。25R線の判定は今までどおり item["allin25"] に横で記録。戻すとき：engine_config.json の "switch4" を消す
        _r56 = None
        if CFG.get("prod56") and pkind == "main" and item.get("engine25") in ("allin25", "no_t20"):
            item["engine56"] = "fallback"
            try:
                if _P56 is None:
                    import sim56_prod as _S56
                    if [tuple(int(v) for v in p_) for p_ in PERMS] != _P56S: raise RuntimeError("120通りの並びが違う")
                    _P56 = _S56.Prod(str(day), dict(CFG["prod56"], _keys={k_ for k_, v_ in preds.items() if v_[3] == "main"})); _t(f"新モデルの準備 {len(_P56.by)}R（{_P56.ver}）")
                if isinstance(_P56, Exception): raise _P56
                _r56 = _P56.race(key, CS)
                CS = np.asarray(_r56["q"], float); thr_use = float(_r56["thr"]); stake_mode = "given"; item["engine56"] = _r56["engine"]
            except Exception as e_:
                if _P56 is None: _P56 = e_   # 準備で失敗したら、この回は全部25R線（レースごとにやり直さない）
                _r56 = None; item["engine56_error"] = str(e_)[:120]; print("WARN sim56 本番", key, type(e_).__name__, str(e_)[:160])
        item["stake_mode"] = stake_mode; item["thr_used"] = round(float(thr_use), 6)   # 理由欄（explain.py）が実際の線と金額の決め方を書くため（2026-12-22）
        order = np.argsort(-CS, kind="stable")[:N] if (item.get("engine20") == "pool20" or item.get("engine25") in ("allin25", "no_t20")) else np.argsort(-CS)[:N]
        if _r56 is not None: order = np.array(_r56["order"], int)   # 金額と同じ並び
        conf = float(CS[order].sum())
        st = info.get("st", {}) if info else {}
        parts = {l: info["boats"][l].get("parts", "") for l in info["boats"]} if info else {}
        item.update(conf=conf, win_probs=[float(p) for p in P], weather=w,
                    ex_st={int(k): v for k, v in st.items()}, parts={int(k): v for k, v in parts.items()})
        flags = []
        axis = int(np.argmax(P)) + 1
        if missing:
            flags.append("データ不足（" + "・".join(missing) + "）")
        if st:
            entry_course = st.get(axis, {}).get("course")
            if entry_course is not None and entry_course != axis:
                flags.append(f"展示進入で軸艇が{entry_course}コース（枠なりでない）")
        if CFG.get("skip_parts") and parts.get(axis):
            flags.append(f"軸艇に部品交換あり（{parts[axis]}）")
        if CFG.get("max_wind") is not None and (w.get("wind") or 0) > CFG["max_wind"]:
            flags.append(f"風速{w.get('wind')}m（基準{CFG['max_wind']}m超）")
        vrec = (rec.get("by_venue") or {}).get(item["venue"])
        if vrec and vrec["n"] >= CFG.get("cat_min_n", 50) and vrec["roi"] < CFG.get("roi_target", 0.9):
            flags.append(f"この場のライブ回収率 {vrec['roi']*100:.0f}%（{vrec['n']}R）が90%未満のため絞り込み")
        item["flags"] = flags
        item["model"] = pkind; item["near"] = key in near_set; item["engine"] = eng
        # 見送りにする条件（検証と同じ）：データ不足・風速・場のライブ成績。軸艇の枠なり・部品交換は表示だけ
        hard = [f for f in flags if f.startswith("データ不足") or f.startswith("風速") or f.startswith("この場のライブ回収率")]
        # 2026-12-25〜 25R線（全部入り）で判定したレースは風4m超でも見送りにしない（検証と同じ）。風速は注意書き（info_flags）として表示だけ。
        # 20R版・v2.2 の横の記録（pool20・prod22 など）は今までどおり風の見送りを入れた hard で判定するため、本番の判定だけ hard_p を使う
        hard_p = [f for f in hard if not f.startswith("風速")] if item.get("engine25") in ("allin25", "no_t20") else hard
        # 2027-01-02〜 新モデルに切り替えた後は「この場のライブ回収率が90%未満なら全部見送り」も本番の判定に使わない（過去の検証にも横の記録にも入っていない条件で、50Rたまった場から順に丸ごと止まるため。表示だけ残す）
        if CFG.get("prod56") and item.get("engine56"): hard_p = [f for f in hard_p if not f.startswith("この場のライブ回収率")]
        # 単勝のおすすめ（別枠・2026-12-03〜）：展示ありのモデルで1着確率が最も高い艇が0.75以上なら単勝1点。3連単の判定とは独立
        # 過去の検証：2025年7〜12月 19.7R/日・的中81.0%・回収94.0%、2026年1〜11月 20.6R/日・81.8%・95.0%（公式の単勝払戻）
        _tb = int(np.argmax(P_old)); _tp = float(P_old[_tb])   # 単勝は今までのモデルの確率で（基準0.75はそのモデルで決めたため）
        item["tansho"] = dict(boat=_tb + 1, prob=round(_tp, 4), thr=0.75, go=bool(pkind == "main" and _tp >= 0.75))
        # この回の取得の結果（レースごと）：見送りがデータのそろった判定かを後で確かめるための証拠
        fl = {}
        for e in _SO.FETCH_LOG:
            if e["jcd"] == key[0] and e["rno"] == key[1]:
                fl[e["kind"]] = "ok" if e["ok"] else f"失敗：{e['reason']}"
        if "beforeinfo" not in fl and key in bi_cached:
            fl["beforeinfo"] = f"前回の取得（{bi_cached[key]}）を使用"
        exn = sum(1 for l in range(1, 7) if ((info or {}).get("boats") or {}).get(l, {}).get("ex_time") is not None)
        item["evidence"] = dict(fetch=fl, ex_n=exn, wind=w.get("wind"), wave=w.get("wave"),
                                complete=bool(pkind == "main" and key not in bi_fail and exn == 6 and w.get("wind") is not None and w.get("wave") is not None))
        if pkind == "noex":
            # 展示なしの予想：参考予想としてだけ出す（おすすめにはしない）。展示が6艇そろったら本番の予想に切り替わる
            item["state"] = "skip"; item["info_flags"] = []
            if key in bi_fail:
                # 取れなかったせいで見送りにはしない：「取得失敗」として出し、次の更新（約5分後）で締切まで取り直す
                item["skip_kind"] = "fetchfail"
                item["skip_reason"] = ["取得失敗（公式の直前情報のページを読み込めませんでした）。締切まで次の更新で取り直します。下は展示を使わない参考予想です"]
            else:
                item["skip_kind"] = "noex"
                exnote = f"締切の{NEAR_MIN}分前から展示を取得します" if far else "展示タイムまたは水面気象がまだ出ていません"
                item["skip_reason"] = [f"展示前の予想（{exnote}）。展示が出たら本番の予想で判定します"]
        elif eng == "mix":
            # 2026-12-04 からの本番：混ぜた形の自信度（上位N点の確率の合計。N は engine_config、12/4 夕方から13点）が、検証期間（2025-07〜12）で的中80%になる線以上なら「おすすめ」
            thm = thr_use
            item["info_flags"] = [f for f in flags if f not in hard_p]
            go = conf >= thm and not hard_p
            item["state"] = "bet" if go else "skip"
            if not go:
                reasons = [f for f in hard_p if f.startswith("データ不足")]
                if conf < thm: reasons.append(f"自信度 {conf*100:.1f}% が基準 {thm*100:.1f}% 未満")
                reasons += [f for f in hard_p if not f.startswith("データ不足")]
                item["skip_reason"] = reasons
                item["skip_kind"] = "data" if missing else "conf"
        elif (CFG.get("select") == "select2" or CFG.get("engine") == "mix") and S2CFG:
            # 2026-12-02 からの本番：レース選びの二段目（work/select2.json）。見送り条件はデータ不足・風速・場のライブ成績だけ
            # （検証と同じ条件。軸艇の枠なり・部品交換は表示だけで見送りにはしない）
            sc2 = float(_S2.score(P, C, S2CFG)[0]); th2 = float(S2CFG["thr"])
            item["info_flags"] = [f for f in flags if f not in hard]
            go = sc2 >= th2 and not hard
            item["state"] = "bet" if go else "skip"
            if not go:
                reasons = [f for f in hard if f.startswith("データ不足")]
                if sc2 < th2: reasons.append(f"レース選びの点数 {sc2:.2f} が基準 {th2:.2f} 未満（自信度 {conf*100:.1f}%）")
                reasons += [f for f in hard if not f.startswith("データ不足")]
                item["skip_reason"] = reasons
                item["skip_kind"] = "data" if missing else "conf"
        else:
            go = conf >= thr and not flags
            item["state"] = "bet" if go else "skip"
            if not go:
                reasons = [f for f in flags if f.startswith("データ不足")]
                if conf < thr: reasons.append(f"自信度 {conf*100:.1f}% が基準 {thr*100:.1f}% 未満")
                reasons += [f for f in flags if not f.startswith("データ不足")]
                item["skip_reason"] = reasons
                item["skip_kind"] = "data" if missing else "conf"
        rows = {int(r.lane): r for _, r in g.iterrows()}
        tickets = []
        for rank, ci in enumerate(order, 1):
            a, b, c = (int(v) + 1 for v in PERMS[ci])
            tier = "本命" if rank <= CFG["tiers"][0] else ("抑え" if rank <= CFG["tiers"][1] else "穴")
            od = odds.get(f"{a}-{b}-{c}")
            ra, rb, rc = rows[a], rows[b], rows[c]
            exr = f"展示{int(ra.ex_rank)}位" if pd.notna(ra.ex_rank) else "展示前"
            why = (f"{a}号艇1着：{a}コース1着率{ra.rc_win*100:.0f}%・{exr}／"
                   f"{b}号艇2着：{b}コース2連率{rb.rc_top2*100:.0f}%・勝率{rb.nat_win:.2f}／"
                   f"{c}号艇3着：{c}コース3着内率{rc.rc_top3*100:.0f}%・モーター{rc.motor_2:.0f}%")
            tickets.append(dict(combo=f"{a}-{b}-{c}", prob=float(CS[ci]), tier=tier, odds=od,
                                ev=float(CS[ci] * od) if od else None, why=why))
        item["tickets"] = tickets
        # 穴の参考の目（2026-12-06 ユーザーの選択）：見送りのレースに荒れ度と一緒に出すだけ。おすすめ・13点・金額・判定には使わない。
        # 1号艇以外が1着の目を確率の高い順に CFG["ana_n"] 点（既定8点）。過去の検証（見送りのレース約9万R・100円ずつ）で的中19%・回収78%
        # 並べ方は「穴専用の補正」（work/ana_model.json：1号艇以外が勝ったレースだけで学んだ、選手の強さ・コース・風の補正）を今の確率に足したもの。
        # ファイルが無い・読めない時は今の確率の順
        ana_s = ana_scores(C, rows, (w or {}).get("wind"))
        ana_o = [ci for ci in np.argsort(-ana_s) if int(PERMS[ci][0]) != 0][:int(CFG.get("ana_n", 8))]
        item["ana"] = [dict(combo="%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]), prob=float(C[ci]),
                            odds=odds.get("%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]))) for ci in ana_o]
        # 金額（2026-12-04 から 13点・確率の2乗に比例・100円単位・最低100円。engine_config の stake／budget に従う）。
        # サイトの表示（template.html の stakes）と同じ計算。記録（live_log）にも残して、ライブの回収率を実際の金額で数える
        item["stakes"] = list(_r56["stake"]) if _r56 is not None else stake_amounts(tickets, stake_mode, float(CFG.get("budget", 2400)))
        # 2026-12-22〜：20R版に切り替える前の本番（v2.2：混ぜた形 CS_mix・線 thr_mix・確率の5乗・3,600円）の判定を横で記録する。悪ければ戻せるように
        if CFG.get("prod20") and pkind == "main":
            try:
                op_ = np.argsort(-CS_mix)[:N]; cfp_ = float(np.asarray(CS_mix)[op_].sum())
                item["prod22"] = dict(conf=round(cfp_, 5), thr=round(float(thr_mix), 5),
                                      combos=["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]) for ci in op_],
                                      stake=stake_amounts([dict(prob=float(CS_mix[ci])) for ci in op_], CFG.get("stake", "prob5fit"), float(CFG.get("budget", 3600))),
                                      go=bool(cfp_ >= float(thr_mix) and not hard))
            except Exception as e:
                item["prod22"] = dict(error=str(e)[:120])
        # 切り替え後（2026-12-09〜）：切り替える前の本番（今の確率 C・基準 prod_before の thr・確率の2乗・3,600円）の判定を横で記録する。悪ければ戻せるように
        if CFG.get("_switched") and pkind == "main":
            try:
                pb = CFG.get("prod_before") or {}; op_ = np.argsort(-C)[:N]
                cp_ = ["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]) for ci in op_]; cfp_ = float(C[op_].sum())
                item["prod"] = dict(conf=round(cfp_, 5), thr=float(pb.get("thr")), combos=cp_,
                                    probs=[round(float(C[ci]), 5) for ci in op_],
                                    stake=stake_amounts([dict(prob=float(C[ci])) for ci in op_], pb.get("stake") or "prob2", float(CFG.get("budget", 3600))),
                                    go=bool(cfp_ >= float(pb.get("thr")) and not hard))
            except Exception as e:
                item["prod"] = dict(error=str(e)[:120])
        # ④の並行記録（表示・購入には使わない）：予想時点オッズで12点の一部を入れ替えた案。ルールは2026-12-02に固定（docs/DATA_SPEC.md 17）
        o18 = np.argsort(-C)[:18]
        c18 = ["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]) for ci in o18]; p18 = [float(C[ci]) for ci in o18]
        sw = swap_rule(c18, p18, odds)
        def _stk(cs):
            if not odds or not all(odds.get(c) for c in cs): return None
            w_ = 1 / np.array([odds[c] for c in cs]); return [int(v) for v in np.maximum(100, np.round(2400 * w_ / w_.sum() / 100) * 100)]
        item["shadow"] = dict(combos18=c18, probs18=[round(v, 6) for v in p18], odds_at=item.get("odds_fetched"),
                              odds18=[odds.get(c) for c in c18] if odds else None, swap=sw,
                              stake_cur=_stk(c18[:12]), stake_swap=_stk(sw))
        # ⑤ レース選びの二段目の点数（2026-12-02 からは本番の判定にも使う。上の select2 の分岐を参照）
        if S2CFG:
            try:
                sc = float(_S2.score(P_old, C_old, S2CFG)[0])   # 今までのモデルの点数（混ぜた形が本番の間は裏の記録）
                if pkind == "noex":
                    th_ = (NOEX or {}).get("thr")
                    item["select2"] = dict(score=round(sc, 4), thr=round(th_, 4) if th_ is not None else None, model="noex",
                                           go=False, would_go=bool(th_ is not None and sc >= th_))
                else:
                    item["select2"] = dict(score=round(sc, 4), thr=round(S2CFG["thr"], 4),
                                           go=bool(sc >= S2CFG["thr"] and not missing and (w.get("wind") or 0) <= S2CFG.get("max_wind", 4)))
            except Exception as e:
                item["select2"] = dict(error=str(e)[:120])
        # 今までのモデル（v1.7：LightGBM＋Plackett-Luce＋レース選び select2）を裏で並べて記録する（2026-12-04〜。悪ければ戻せるように）
        if eng == "mix":
            try:
                o12_ = np.argsort(-C_old)[:12]; oc_ = ["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]) for ci in o12_]
                so_ = float(_S2.score(P_old, C_old, S2CFG)[0]) if S2CFG else None
                item["old"] = dict(conf=round(float(C_old[o12_].sum()), 5), combos=oc_,
                                   s2=round(so_, 4) if so_ is not None else None, thr=round(float(S2CFG["thr"]), 4) if S2CFG else None,
                                   go=bool(so_ is not None and so_ >= float(S2CFG["thr"]) and not hard), stake=_stk(oc_),
                                   axis=int(np.argmax(P_old)) + 1)
            except Exception as e:
                item["old"] = dict(error=str(e)[:120])
        # 2026-12-04 まで本番だった形（混ぜた形・12点・払戻をそろえる配分・基準 0.726191）を同じレースで裏に記録する。
        # 13点・確率の2乗の配分と1か月ほど比べて、悪ければ戻せるように（engine_config の prev12）
        if eng == "mix" and CFG.get("prev12"):
            try:
                pv = CFG["prev12"]; o12p = np.argsort(-C)[:int(pv["N"])]
                c12p = ["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]) for ci in o12p]; cf12 = float(C[o12p].sum())
                item["prev12"] = dict(conf=round(cf12, 5), thr=float(pv["thr"]), combos=c12p, stake=_stk(c12p),
                                      go=bool(cf12 >= float(pv["thr"]) and not hard and pkind != "noex"))
            except Exception as e:
                item["prev12"] = dict(error=str(e)[:120])
        # ⑥ オッズで選ぶ形の並行記録（表示・購入には使わない。2026-12-03 ユーザーの依頼で開始）
        # 予想時点の3連単オッズを確率に直し（1/オッズを合計1に）、モデルと 0.1:0.9 で掛け合わせた確率の上位12点を買う形。
        # 12点の確率の合計が 0.6973 以上・風速4m以下で「買う」。基準は検証期間（2025-07〜12）で1日約15Rになる値
        try:
            if odds and len([v for v in odds.values() if v]) >= 110:
                cs_ = ["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[i]) for i in range(len(PERMS))]
                ov_ = np.array([odds.get(c) or np.nan for c in cs_], float)
                iq_ = np.where(np.isfinite(ov_) & (ov_ > 0), 1 / np.where(ov_ > 0, ov_, 1), 0.0); q_ = iq_ / iq_.sum()
                bl_ = np.power(np.clip(C, 1e-12, 1), 0.1) * np.power(np.clip(q_, 1e-12, 1), 0.9); bl_ = bl_ / bl_.sum()
                o12 = np.argsort(-bl_)[:12]; sc_ = float(bl_[o12].sum()); c12 = [cs_[i] for i in o12]
                item["market15"] = dict(score=round(sc_, 4), thr=0.6973, combos=c12, odds=[odds.get(c) for c in c12],
                                        stake=_stk(c12), odds_at=item.get("odds_fetched"),
                                        go=bool(sc_ >= 0.6973 and not missing and (w.get("wind") or 0) <= 4 and pkind != "noex"))
        except Exception as e:
            item["market15"] = dict(error=str(e)[:120])
        # ⑦ 3連単の改良形の並行記録（表示・購入・本番の判定には使わない。2026-12-07 ユーザーの依頼「両方記録して」。src/scripts/rec_v3.py）
        # 本番の確率を補正（選手の強さの差・今節の機力・進入の傾向・枠・風×枠）した上位13点、金額は確率の5乗に比例（3,600円）
        if rec_tr is not None and pkind == "main":
            try:
                item["rec_v3"] = _R3.record(C, rows, w.get("wind"), rec_tr, key[0], key[1], PERMS, hard, pkind)
            except Exception as e:
                item["rec_v3"] = dict(error=str(e)[:120])
        # ⑨ 3連単の連鎖モデルの並行記録（表示・購入・本番の判定には使わない。2026-12-08 ユーザーの依頼「本番にも使えるくらいに仕上げて」。src/scripts/chain_v1.py）
        # 改良形の補正＋展示・F持ち・直近ST＋1着→2着→3着の枠のつながり。上位13点と上位20点、金額は確率の5乗に比例（3,600円）
        if rec_tr is not None and chain_hs is not None and pkind == "main":
            try:
                _bt = bb_today[(bb_today.jcd.astype(int) == key[0]) & (bb_today.rno.astype(int) == key[1])]
                _tob = {int(l_): int(t_) for l_, t_ in zip(_bt.lane, pd.to_numeric(_bt.toban, errors="coerce")) if pd.notna(t_)}
                _ex = _CH.boat_extra(bi.get(key), _tob, chain_hs)
                item["chain"] = _CH.record(C, rows, w.get("wind"), rec_tr, _ex, key[0], key[1], PERMS, hard, pkind)
            except Exception as e:
                item["chain"] = dict(error=str(e)[:120])
            # ⑩ 連鎖＋改良形を混ぜた形の並行記録（表示・購入・本番の判定には使わない。2026-12-08 ユーザーの依頼「最適解の混ぜ方をして本番で使えるようにして」。src/scripts/mix13.py）
            # 連鎖 0.65：改良形 0.35 の確率平均の上位13点、金額は確率の5乗に比例（3,600円）
            try:
                import mix13 as _MX
                _pc = _CH.probs(C, rows, w.get("wind"), rec_tr, _ex, key[0], key[1], PERMS)
                _pr = _R3.probs(C, rows, w.get("wind"), rec_tr, key[0], key[1], PERMS)
                item["mix13"] = _MX.record(_pc, _pr, w.get("wind"), PERMS, hard, pkind)
            except Exception as e:
                item["mix13"] = dict(error=str(e)[:120])
        # ⑪ 着差補正つき13点の並行記録（表示・購入・本番の判定には使わない。2026-12-12 ユーザーの依頼「記録して」。src/scripts/margin13.py）
        # 本番の混ぜた形の120通り（CS）を、2日前までの公式成績から作った過去の着差で補正した上位13点。線・金額・見送りは本番と同じ
        if item.get("engine13") == "mix13" and pkind == "main":
            try:
                import margin13 as _MG
                _bm = bb_today[(bb_today.jcd.astype(int) == key[0]) & (bb_today.rno.astype(int) == key[1])]
                _ro = {int(r_.lane): (int(r_.toban), int(r_.motor)) for r_ in _bm.itertuples()}
                item["margin13"] = _MG.record(CS_mix, str(day), key[0], _ro, w.get("wind"), PERMS, hard, pkind)
            except Exception as e:
                item["margin13"] = dict(error=str(e)[:120])
        # ⑫ Trio20（ChatGPT の独立モデル）の並行記録（表示・購入・本番の判定には使わない。2026-12-12 ユーザーの依頼「Trio20も記録して」。src/scripts/trio20.py）
        # 本番の確率は使わない。直前情報（展示・ST・進入・チルト・風・波）と番組表・2日前までの成績から120通りの確率、上位13点、線0.7399、金額は確率の5乗に比例（3,600円）
        if pkind == "main" and info:
            if not _t20done:   # 20R版が本番の時は判定の前に計算済み（同じ値を使い回す）
                try:
                    import trio20 as _T20
                    item["trio20"], _t20p = _T20.record_with_probs(day, key[0], key[1], info)
                except Exception as e:
                    item["trio20"] = dict(error=str(e)[:120]); _t20p = None
            # ⑬ 本番×Trio20 の20R版（13点）の並行記録（表示・購入・本番の判定には使わない。2026-12-14 ユーザーの選択「まず横で記録」。src/scripts/pool20.py）
            # 本番の120通りと Trio20 の120通りを半々で混ぜ、線0.73898・確率の6乗。Trio20 が無い時は本番と同じ判定。120通りは snapshots/pool20_p120/ に残す
            try:
                import pool20 as _PL
                _T = _PL.t20_in_perms(_t20p, PERMS) if _t20p is not None else None
                item["pool20"] = _PL.record(CS_mix, _T, thr_mix, item.get("engine13") == "mix13", hard, pkind, w.get("wind"), PERMS)
                _PL.save_p120(day, key[0], key[1], now.isoformat(timespec="seconds"), CS_mix, _T)
            except Exception as e:
                item["pool20"] = dict(error=str(e)[:120])
            # ⑭ 全部入り13点の25R線の並行記録（表示・購入・本番の判定には使わない。2026-12-20 ユーザーの返事「25R線を記録して」。src/scripts/allin25.py）
            # 本番が20R版になっても土台は混ぜた形 v2.2 の120通り（CS_mix・thr_mix）。連鎖・改良形・土台・Trio20・Margin13の120通りを重み付きに合わせ、線0.73709・確率の6乗・風の見送りなし。Trio20が無い時は本番の確率で線0.75268
            try:
                import allin25 as _AL
                _ok_al = item.get("engine13") == "mix13"
                _T_al = None; _q_al = None
                try:
                    import pool20 as _PL2
                    _T_al = _PL2.t20_in_perms(_t20p, PERMS) if _t20p is not None else None
                except Exception:
                    _T_al = None
                if _ok_al and _T_al is not None and rec_tr is not None and chain_hs is not None:
                    _bt_al = bb_today[(bb_today.jcd.astype(int) == key[0]) & (bb_today.rno.astype(int) == key[1])]
                    _tob_al = {int(l_): int(t_) for l_, t_ in zip(_bt_al.lane, pd.to_numeric(_bt_al.toban, errors="coerce")) if pd.notna(t_)}
                    _ex_al = _CH.boat_extra(bi.get(key), _tob_al, chain_hs)
                    _pc_al = _CH.probs(C, rows, w.get("wind"), rec_tr, _ex_al, key[0], key[1], PERMS)
                    _pr_al = _R3.probs(C, rows, w.get("wind"), rec_tr, key[0], key[1], PERMS)
                    _m13_al = None
                    try:
                        import margin13 as _MG2
                        _ro_al = {int(r_.lane): (int(r_.toban), int(r_.motor)) for r_ in _bt_al.itertuples()}
                        _m13_al = _MG2.probs(CS_mix, _MG2.features(str(day), key[0], _ro_al), PERMS)
                    except Exception:
                        _m13_al = None
                    _q_al = _AL.combine(_pc_al, _pr_al, C, _T_al, _m13_al, CS_mix)
                item["allin25"] = _AL.record(_q_al, CS_mix, thr_mix, _ok_al, hard, pkind, PERMS)
                _AL.save_p120(day, key[0], key[1], now.isoformat(timespec="seconds"), _q_al)
            except Exception as e:
                item["allin25"] = dict(error=str(e)[:120])
        if key in lab_out and pkind == "main":
            try:
                lo_ = lab_out[key]
                def _tk(v): return v.split() if isinstance(v, str) and v else None
                item["lab"] = dict(skip=lo_.get("skip_reason") or None,
                                   f1=dict(buy=bool(lo_.get("f1_buy")), K=int(lo_["f1_K"]) if pd.notna(lo_.get("f1_K")) else None, tickets=_tk(lo_.get("f1_tickets"))),
                                   f2=dict(buy=bool(lo_.get("f2_buy")), win_p=float(lo_["f2_win_p"]) if pd.notna(lo_.get("f2_win_p")) else None,
                                           K2=int(lo_["f2_K2"]) if pd.notna(lo_.get("f2_K2")) else None, win=lo_.get("f2_win") if isinstance(lo_.get("f2_win"), str) else None,
                                           qui=_tk(lo_.get("f2_quinella"))))
            except Exception as e:
                item["lab"] = dict(error=str(e)[:120])
        # ⑧ 40倍狙い3点の並行記録（表示・購入・本番の判定には使わない。2026-12-07 ユーザーの依頼「記録して」）
        # 本番の確率で「1号艇が負ける確率」が0.7以上のレースだけ、1号艇以外が1着で確率0.2〜1.5%の目を確率の高い順に3点、各100円。
        # 過去の検証（オッズは使わない）：2026年1〜11月で1日約16R・的中4.4%・回収88%、2024年7月〜2025年12月の各半年は回収71〜83%
        if pkind == "main":
            try:
                Cq = np.asarray(C, float); Cq = Cq / Cq.sum()
                q40 = float(1.0 - Cq[PERMS[:, 0] == 0].sum())
                cand = [ci for ci in np.argsort(-Cq) if int(PERMS[ci][0]) != 0 and 0.002 <= Cq[ci] <= 0.015][:3]
                item["ana40"] = dict(q=round(q40, 4), go=bool(q40 >= 0.7 and len(cand) > 0),
                                     combos=["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]) for ci in cand],
                                     probs=[round(float(Cq[ci]), 5) for ci in cand])
            except Exception as e:
                item["ana40"] = dict(error=str(e)[:120])
        # 割（モデルの確率×その時点のオッズ）。本番の配分（上の金額）で買った場合の期待払戻÷投資
        if odds and all(t["odds"] for t in tickets):
            pr = np.array([t["prob"] for t in tickets]); od_ = np.array([t["odds"] for t in tickets])
            am = np.array(item["stakes"], float)
            item["value"] = float((pr * am * od_).sum() / am.sum())
        else:
            item["value"] = None
        if item["state"] == "bet" and CFG.get("value_skip") is not None and item["value"] is not None and item["value"] < CFG["value_skip"]:
            item["state"] = "skip"; item["skip_kind"] = "value"
            item["skip_reason"] = [f"割が悪い（レースの割 {item['value']:.2f} が基準 {CFG['value_skip']} 未満）"]
        if CFG.get("budget_alpha") is not None and CFG.get("budget_g_mean"):
            g = max(conf, 1e-6) ** CFG["budget_alpha"] * max(item["value"] or 1, 1e-6) ** CFG["budget_beta"]
            item["budget_mult"] = float(g / CFG["budget_g_mean"])
        # 厳選マーク（2026-12 シミュレーションで採用候補）：買い方は同じ。条件に当てはまる「予想する」レースに印を付けるだけ
        pk = CFG.get("pick_rule") or {}
        grade = (bi.get((int(item["jcd"]), int(item["rno"]))) or {}).get("grade")
        item["grade"] = grade
        item["pick"] = bool(item["state"] == "bet" and (int(item["jcd"]) in pk.get("jcd", []) or grade in pk.get("grade", [])))
        item["boat_reasons"] = {l: reasons_for(rows[l], "1着" if l == axis else "2-3着") for l in rows}
        item["axis"] = axis
        # 予想・見送りの理由（判断に使った数字だけから作る。explain.py）
        try:
            sh_, fs_e = contribs.get(key, (None, FEATS))
            # 理由は買い目を選んだ確率（CS：混ぜた形に今節・展示・スタートの補正をかけたもの）で書く。1着確率もその確率から
            _CSx = np.asarray(CS, float); _P1 = _EX._marg(_CSx)[0] if item.get("engine13") == "mix13" else P
            _mx = mixx.get(key) if engines.get(key) == "mix" else None
            if _mx is not None: _mx = dict(_mx, base=P, corrected=item.get("engine13") == "mix13")
            item["explain"] = _EX.build(item, _P1, _CSx, preds[key][2], sh_, fs_e, [t["combo"] for t in tickets], pkind, S2CFG, CFG,
                                        near_min=NEAR_MIN, venue=item["venue"], rl=rl,
                                        mixx=_mx, kim=kim_st)
        except Exception as e_:
            print("WARN explain", key, e_)
        results.append(item)
    # 場の特性（公式データから計算）: features の v_* 列（その日より前の結果から）
    vt = {}
    if live_kb:
        for (jcd, rno), (P_, C_, g_, _k) in preds.items():
            r0 = g_.iloc[0]
            vt[jcd] = {k: (None if pd.isna(r0.get(k)) else float(r0.get(k))) for k in _F.VENUE_FEATS}
    for it in results:
        it["venue_traits"] = vt.get(it["jcd"])
    # venue summary
    venues = []
    for jcd, gr in br_today.groupby("jcd"):
        gr = gr.sort_values("rno")
        last = gr.deadline.max(); first = gr.deadline.min()
        kind = "ミッドナイト" if last >= "22:00" else ("ナイター" if last >= "19:30" else ("モーニング" if first < "09:30" else "デイ"))
        nxt = gr[gr.status == "open"].sort_values("deadline")
        nmz = float((bb_today[bb_today.jcd == jcd].motor_2 <= 0).mean()) if len(bb_today[bb_today.jcd == jcd]) else None
        venues.append(dict(jcd=int(jcd), venue=VENUES.get(int(jcd)), kind=kind, first=first, last=last, races=len(gr), newmotor=nmz,
                           water=vstat.get(str(int(jcd)), {}).get("water"), tidal=vstat.get(str(int(jcd)), {}).get("tide"), traits=vt.get(int(jcd)),
                           next_rno=int(nxt.iloc[0].rno) if len(nxt) else None,
                           next_deadline=nxt.iloc[0].deadline if len(nxt) else None,
                           title=str(gr.iloc[0].title)))
    return dict(generated=now.isoformat(), day=str(day), races=results, venues=venues, config=CFG,
                b_fetched=b_time, history_to=hist_to)

if __name__ == "__main__":
    out = run()
    json.dump(out, open(f"{W}/live_today.json", "w"), ensure_ascii=False, default=float)
    with open(f"{W}/live_log.jsonl", "a", encoding="utf-8") as f:
        for r in out["races"]:
            if r["state"] in ("bet", "skip") and not (r.get("model") == "noex" and not r.get("near")):
                f.write(json.dumps(dict(day=out["day"], jcd=r["jcd"], rno=r["rno"], venue=r["venue"], state=r["state"],
                                        conf=r.get("conf"), combos=[t["combo"] for t in r.get("tickets", [])],
                                        probs=[round(t["prob"], 5) for t in r.get("tickets", [])], deadline=r.get("deadline"),
                                        skip_kind=r.get("skip_kind"), skip_reason=r.get("skip_reason"), pick=r.get("pick"), grade=r.get("grade"), shadow=r.get("shadow"), select2=r.get("select2"), old=r.get("old"), prev12=r.get("prev12"), stakes=r.get("stakes"), engine=r.get("engine"), market15=r.get("market15"), tansho=r.get("tansho"), rec_v3=r.get("rec_v3"), lab=r.get("lab"), ana40=r.get("ana40"), chain=r.get("chain"), mix13=r.get("mix13"), margin13=r.get("margin13"), trio20=r.get("trio20"), pool20=r.get("pool20"), allin25=r.get("allin25"), prod=r.get("prod"), prod22=r.get("prod22"), engine20=r.get("engine20"), engine25=r.get("engine25"), engine56=r.get("engine56"), engine56_error=r.get("engine56_error"), stake_mode=r.get("stake_mode"), engine13=r.get("engine13"),
                                        win_probs=[round(float(v), 4) for v in r.get("win_probs") or []] or None, ana=[t["combo"] for t in r.get("ana") or []] or None,
                                        wx=dict(wind=(r.get("weather") or {}).get("wind"), wave=(r.get("weather") or {}).get("wave")),
                                        ex_st=r.get("ex_st"),
                                        model=r.get("model"), evidence=r.get("evidence"), version=CFG["version"], at=out["generated"]), ensure_ascii=False) + "\n")
    # 予想を出した時点の全文（理由・展開予想・買い目ごとの理由・その時のオッズ）を日付ごとに保存する（2026-12-03〜）。
    # 履歴で結果を押したときに、その時の予想をそのまま見せるため。上の live_log と同じレースだけ、同じ時刻（at）で上書きするので、
    # 締切前の最後の判定（＝履歴の行）と同じものが残る。表示用の取得状況（datacheck）などは入れない
    try:
        DD = f"{W}/pred_detail"; os.makedirs(DD, exist_ok=True)
        fd = f"{DD}/{out['day']}.json"
        dm = json.load(open(fd, encoding="utf-8")) if os.path.exists(fd) else {}
        keep = ("state", "skip_kind", "skip_reason", "conf", "select2", "value", "odds_fetched", "deadline", "pick", "grade", "model", "tickets", "explain", "engine20", "engine25", "engine56", "stake_mode", "stakes")
        for r in out["races"]:
            if r["state"] in ("bet", "skip") and not (r.get("model") == "noex" and not r.get("near")):
                dm[f"{r['jcd']}-{r['rno']}"] = dict(at=out["generated"], **{k: r.get(k) for k in keep})
        tmp = fd + ".tmp"
        json.dump(dm, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"), default=float)
        os.replace(tmp, fd)
    except Exception as e_:
        print("WARN pred_detail", e_)
    from collections import Counter
    print(out["generated"], Counter(r["state"] for r in out["races"]))
    # 取得の記録：1日ごとの件数を ops/fetch_stats.json に積み上げる（ops_status.py が ops/status.json に今日の分を写す）
    try:
        FS = f"{ROOT}/ops/fetch_stats.json"
        os.makedirs(os.path.dirname(FS), exist_ok=True)
        fs = json.load(open(FS)) if os.path.exists(FS) else {}
        d = fs.setdefault(out["day"], dict(runs=0, pages=0, ok_first=0, ok_after_retry=0, failed=0, by_kind={}, failed_races={}, fetchfail_judged={}))
        d["runs"] += 1
        acc = _SO.access_summary()
        d["requests"] = d.get("requests", 0) + acc["requests"]           # 公式サイトへの実際のアクセス数（取り直しを含む）
        d["peak_per_min"] = max(d.get("peak_per_min", 0), acc["peak_per_min"])
        d["max_requests_in_run"] = max(d.get("max_requests_in_run", 0), acc["requests"])
        if acc["refused"]: d["refused_runs"] = d.get("refused_runs", 0) + 1
        d["held"] = d.get("held", 0) + sum(1 for e in _SO.FETCH_LOG if e.get("held"))
        for e in _SO.FETCH_LOG:
            d["pages"] += 1
            k = d["by_kind"].setdefault(e["kind"], dict(pages=0, failed=0, retried_ok=0))
            k["pages"] += 1
            if not e["ok"]:
                d["failed"] += 1; k["failed"] += 1
                rk = f"{VENUES.get(e['jcd'], e['jcd'])}{e['rno']}R" if e["rno"] else f"{VENUES.get(e['jcd'], e['jcd'])}（得点率）"
                d["failed_races"].setdefault(rk, []).append(f"{out['generated'][11:16]} {e['kind']} {e['reason']}")
            elif e["tries"] > 1:
                d["ok_after_retry"] += 1; k["retried_ok"] += 1
            else:
                d["ok_first"] += 1
        for r in out["races"]:
            if r.get("skip_kind") == "fetchfail":
                d["fetchfail_judged"][f"{r['venue']}{r['rno']}R"] = f"{out['generated'][11:16]}（締切{r['deadline']}）"
        for k_ in sorted(fs)[:-7]: fs.pop(k_)
        json.dump(fs, open(FS, "w"), ensure_ascii=False, indent=1)
        # 直前情報が取れないレースがある時は、次の回を少し早めに（1分後）起動する（refresh.yml が見る）。
        # ただし公式サイトに断られた（403・429）回は早めない：断られたのは控えるべき合図なので、次の回は通常どおり5分後（2026-12-03）
        if acc["refused"] is None and any(r.get("skip_kind") == "fetchfail" for r in out["races"]):
            open(f"{W}/fetch_blocked", "w").write(out["generated"])
        elif os.path.exists(f"{W}/fetch_blocked"):
            os.remove(f"{W}/fetch_blocked")
        print(f"[fetch] この回 {len(_SO.FETCH_LOG)}ページ・公式へのアクセス {acc['requests']}件（1分あたり最大 {acc['peak_per_min']}件）・失敗 {sum(1 for e in _SO.FETCH_LOG if not e['ok'])}・取り直して取得 {sum(1 for e in _SO.FETCH_LOG if e['ok'] and e['tries'] > 1)}"
              + (f"・公式に断られた（HTTP {acc['refused']}）{'→この回は取得を控えた' if acc['stopped'] else ''}" if acc["refused"] else ""), flush=True)
    except Exception as e_:
        print("WARN fetch_stats", e_)
    # 締切が近いのに展示が取れず予想できていないレース（取りこぼしの調査用。ログに出すだけ）
    _now = dt.datetime.fromisoformat(out["generated"])
    for r in out["races"]:
        if r["state"] == "waiting" and r.get("deadline"):
            h, m = map(int, r["deadline"].split(":"))
            left = (h * 60 + m) - (_now.hour * 60 + _now.minute)
            if 0 < left <= 12:
                print(f"[waiting-near] {r['venue']}{r['rno']}R 締切{r['deadline']}（あと{left}分）展示未取得")
        if r.get("model") == "noex" and r.get("near") and r.get("deadline"):
            h, m = map(int, r["deadline"].split(":"))
            left = (h * 60 + m) - (_now.hour * 60 + _now.minute)
            if 0 < left <= 12:
                print(f"[noex-near] {r['venue']}{r['rno']}R 締切{r['deadline']}（あと{left}分）展示なしの予想で記録")
    _t("完了")
