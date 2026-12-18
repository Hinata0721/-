"""予想・見送りの理由（src/scripts/explain.py）の試験（2026-12-02、ユーザーの依頼「なんでその予想をしたのかちゃんとした理由を出して」）。
手動のワークフロー explain_test.yml から動かす。コミット・公開はしない。

1) 作り物のデータで：理由の文が判断（state・見送りの種類・条件の値）と食い違わないこと。
2) 本物で（lightgbm がある時）：EXPLAIN_DAY の EXPLAIN_TIMES（JST）の時点として predict.run() を動かし、
   - 寄与（pred_contrib）の合計がモデルの出力と一致する（理由が本当にモデルの中身から来ている）
   - レース選びの点数を項目に分けた合計が、判定に使った点数と一致する
   - 予想あり・見送りのどのレースにも理由が付き、結論の文が判定と合っている
   を確かめる。最後に表示確認用のレース（理由つき）を JSON で出す。
"""
import datetime as dt, json, math, os, sys, types
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
sys.path.insert(0, ROOT + "/src/scripts")
FAILS = []
def check(name, cond, detail=""):
    print(("OK   " if cond else "FAIL ") + name + (f"  {detail}" if detail else ""), flush=True)
    if not cond: FAILS.append(name)

try:
    import lightgbm  # noqa
    HAVE_LGB = True
except ImportError:
    sys.modules["lightgbm"] = types.ModuleType("lightgbm"); HAVE_LGB = False
import numpy as np, pandas as pd
import explain as E, select2 as S2
from model import combo_probs, PERMS
CFG = json.load(open(ROOT + "/work/engine_config.json")); S2C = S2.load(ROOT)
JST = dt.timezone(dt.timedelta(hours=9))

def fake_race(P, state, skip_kind=None, wind=2, flags=(), near=True, model="main", ex_st=None, rl=None):
    P = np.asarray(P, float); P = P / P.sum()
    C = combo_probs(P[None], CFG["a"], CFG["b"])[0]
    order = np.argsort(-C)[:12]
    combos = ["%d-%d-%d" % tuple(int(v) + 1 for v in PERMS[ci]) for ci in order]
    g = pd.DataFrame([dict(lane=l, vc_win=.5 if l == 1 else .1, rc_win=.4, rc_top2=.6, rc_top3=.7, rc_n=20, cls_n=4 - (l > 3),
                           nat_win=7 - l * .3, motor_2=40 + l, boat_2=30, ex_time=6.7 + l * .01, ex_diff=l * .01, avg_st=.15, rc_st=.14,
                           ser_n=3, ser_avg=2.5, loc_win=6, weight=52, age=30, wind=wind, wave=2, v_c1_90=.55, v_nige_90=.5, v_sashi_90=.15, v_makuri_90=.2) for l in range(1, 7)])
    feats = ["lane", "vc_win", "rc_win", "nat_win", "motor_2", "ex_time", "wind"]
    sh = np.zeros((6, len(feats) + 1)); sh[:, 0] = [1.2, -.1, -.2, -.3, -.4, -.5]; sh[:, 2] = [.3, .2, -.1, 0, 0, 0]; sh[:, 4] = [-.3, .1, .1, 0, 0, 0]
    item = dict(state=state, skip_kind=skip_kind, flags=list(flags), info_flags=[], near=near, conf=float(C[order].sum()),
                weather=dict(wind=wind, wave=2), evidence=dict(ex_n=6 if model == "main" else 3, wind=wind, wave=2, fetch={"beforeinfo": "失敗：HTTP 403"}),
                entries=[dict(lane=l, name=f"選手{l}") for l in range(1, 7)], ex_st=ex_st or {})
    return E.build(item, P, C, g, sh, feats, combos, model, S2C, CFG, venue="テスト", rl=rl)

print("== 作り物のデータ")
ex = fake_race([.8, .08, .06, .03, .02, .01], "bet")
check("予想あり：結論が「予想します」", "予想します" in ex["head"], ex["head"])
check("予想あり：結論に自信度と基準", "自信度）が" in ex["head"] and "基準" in ex["head"], ex["head"])
check("予想あり：本命は確率トップの艇", ex["axis"]["lane"] == 1)
check("予想あり：決め手が出る（寄与が正の項目だけ）", ex["axis"]["plus"] and "1号艇の枠" in ex["axis"]["plus"][0], str(ex["axis"]))
check("予想あり：不安材料は寄与が負の項目", ex["axis"]["minus"] and "モーター" in ex["axis"]["minus"][0], str(ex["axis"]["minus"]))
check("予想あり：相手に本命を含めない", all(p["lane"] != 1 for p in ex["partners"]))
ex = fake_race([.35, .3, .15, .1, .06, .04], "skip", "conf")
if CFG.get("select") == "select2":
    check("見送り（点数）：結論に「届きません」と必要な見込み", "届きません" in ex["head"] and "目安" in ex["head"], ex["head"])
    check("見送り（点数）：条件の表で点数が×", any(c["label"] == "レース選びの点数" and c["ok"] is False for c in ex["checks"]))
else:   # 2026-12-04〜 混ぜた形：自信度（13点の確率の合計）で判定
    check("見送り（自信度）：結論に「届きません」", "自信度が" in ex["head"] and "届きません" in ex["head"], ex["head"])
    check("見送り（自信度）：条件の表で自信度が×", any(c["label"] == "自信度" and c["ok"] is False for c in ex["checks"]))
ex = fake_race([.8, .08, .06, .03, .02, .01], "skip", "conf", wind=6, flags=["風速6m（基準4m超）"])
check("見送り（風）：結論に風速", "風速が6m" in ex["head"], ex["head"])
ex = fake_race([.5, .2, .1, .1, .05, .05], "skip", "fetchfail", model="noex")
check("取得失敗：結論が取得失敗", "読み込めなかった" in ex["head"] and ex["checks"][0]["note"].startswith("失敗"), ex["head"])
ex = fake_race([.5, .2, .1, .1, .05, .05], "skip", "noex", model="noex")
check("展示前：結論が展示前", "展示がまだ出ていない" in ex["head"] and ex["checks"][0]["value"] == "3/6艇", ex["head"])

print("== 決まり手の集計（作り物）")
_kb = pd.DataFrame([dict(date=pd.Timestamp("2026-01-0%d" % d), jcd=1, rno=r, toban=4000 + l, course=l, finish=((l + r + d) % 6) + 1)
                    for d in range(1, 4) for r in range(1, 5) for l in range(1, 7)])
_kr = pd.DataFrame([dict(date=pd.Timestamp("2026-01-0%d" % d), jcd=1, rno=r, kimarite="差し" if r % 2 else "まくり") for d in range(1, 4) for r in range(1, 5)])
KS = E.kimarite_stats(_kr, _kb, [4001, 4002, 4005])
check("決まり手：出走数", KS[(4002, 2)]["n"] == 12, str(KS.get((4002, 2))))
check("決まり手：1着の数と決まり手の合計が合う", all(v["w"] == sum(v["k"].values()) for v in KS.values()))
check("決まり手：文", "2コースで過去12走" in E.kim_text(KS, 4002, 2), E.kim_text(KS, 4002, 2))
check("決まり手：記録なし", "記録なし" in E.kim_text(KS, 4003, 3))
C_ = combo_probs(np.array([[.6, .15, .1, .08, .05, .02]]), CFG["a"], CFG["b"])[0]
q2 = E.cond2(C_, 1); q3 = E.cond3(C_, 1, 2)
check("条件付き：2着の確率の合計が1・1号艇は0", abs(q2.sum() - 1) < 1e-9 and q2[0] == 0)
check("条件付き：3着の確率の合計が1", abs(q3.sum() - 1) < 1e-9 and q3[0] == 0 and q3[1] == 0)

print("== 展開予想（作り物）")
EXST = {1: dict(course=1, st=.12, raw=".12"), 2: dict(course=2, st=.09, raw=".09"), 3: dict(course=3, st=-.01, raw="F.01"),
        4: dict(course=4, st=.15, raw=".15"), 5: dict(course=5, st=.11, raw=".11"), 6: dict(course=6, st=.13, raw=".13")}
ex = fake_race([.8, .08, .06, .03, .02, .01], "bet", ex_st=EXST, rl={4: dict(F=1)})
tk = ex.get("tenkai") or {}
txt = " ".join(s["text"] for s in tk.get("steps", []))
check("展開：4つの段がそろう", [s["k"] for s in tk.get("steps", [])] == ["start", "turn1", "place", "upset"], str(ex.get("tenkai_error")))
check("展開：枠なり・展示ST最速（Fを除く）", "枠なり" in txt and "2号艇の.09が最速" in txt, tk["steps"][0]["text"])
check("展開：展示のFを書く", "展示でフライング：3号艇" in txt)
check("展開：F持ちは出走表のFから", "4号艇（F1）" in txt)
check("展開：逃げが本線", "1コースから逃げ切るのが本線" in txt, tk["steps"][1]["text"])
check("展開：1号艇が1着のときの2着を条件付きの確率で", "1号艇が1着のとき、2着は" in txt, tk["steps"][2]["text"])
check("展開：崩れるならの艇", "崩れるなら" in txt, tk["steps"][1]["text"])
pl = ex.get("plan") or {}
check("13点の理由：選び方・自信度・1着別", len(pl.get("lines", [])) >= 3 and "上から" in pl["lines"][0] and "1着別" in pl["lines"][2], str(pl or ex.get("plan_error")))
check("13点の理由：1着別の点数の合計＝点数", sum(b["n"] for b in pl.get("by_first", [])) == 12)
dt_ = ex.get("data") or []
check("データ比較：6艇", len(dt_) == 6 and dt_[0]["cls"] == "A1", str(ex.get("data_error")))
check("展開：場の決まり手", "逃げ50%" in txt)
check("展開：値の抜けがない", all(w not in txt for w in ("None", "nan", "{", "}")), txt)
check("展開：着順の確率の合計が1", all(abs(sum(r[k] for r in tk["table"]) - 1) < 1e-3 for k in ("p1", "p2", "p3")))
ex = fake_race([.35, .3, .15, .1, .06, .04], "skip", "conf", ex_st={1: dict(course=1, st=.1, raw=".10"), 2: dict(course=3, st=.1, raw=".10"),
               3: dict(course=2, st=.1, raw=".10"), 4: dict(course=4, st=.1, raw=".10"), 5: dict(course=5, st=.1, raw=".10"), 6: dict(course=6, st=.1, raw=".10")})
txt = " ".join(s["text"] for s in ex["tenkai"]["steps"])
check("展開（見送り）：本命が絞れない理由", "競り合い、本命が絞り切れません" in txt, ex["tenkai"]["steps"][1]["text"])
check("展開（見送り）：進入の変化", "2号艇が3コース" in txt, ex["tenkai"]["steps"][0]["text"])
check("展開（見送り）：F持ちなしなら書かない", "F持ち" not in txt)
ex = fake_race([.8, .08, .06, .03, .02, .01], "skip", "conf")
check("展開（見送り・1着は固い）：2着・3着が割れていると書く", "収まり" in ex["tenkai"]["lead"], ex["tenkai"]["lead"])
ex = fake_race([.51, .17, .14, .1, .05, .03], "skip", "conf")
txt = ex["tenkai"]["lead"] + " ".join(s["text"] for s in ex["tenkai"]["steps"])
check("展開（見送り・差がある）：競り合いと書かない", "競り合い" not in txt and "本命と言い切れ" in txt, txt[:160])
ex = fake_race([.5, .2, .1, .1, .05, .05], "skip", "noex", model="noex")
check("展開（展示前）：進入は分からない", "展示前のため" in ex["tenkai"]["steps"][0]["text"])

if HAVE_LGB and os.environ.get("EXPLAIN_LIVE", "1") == "1":
    import lightgbm as lgb
    import predict as PR
    day = dt.date.fromisoformat(os.environ.get("EXPLAIN_DAY") or str((dt.datetime.now(JST) - dt.timedelta(days=1)).date()))
    sample = []
    for hm in os.environ.get("EXPLAIN_TIMES", "11:30,15:00,19:30").split(","):
        h, m = map(int, hm.split(":"))
        now = dt.datetime.combine(day, dt.time(h, m), JST)
        out = PR.run(day=day, now=now)
        rs = [r for r in out["races"] if r["state"] in ("bet", "skip")]
        near = [r for r in rs if r.get("near")]
        print(f"== 本物 {day} {hm}：判定 {len(rs)}R（締切の近い {len(near)}R）",
              {k: sum(1 for r in near if (r['state'], r.get('skip_kind')) == k) for k in {(r['state'], r.get('skip_kind')) for r in near}})
        check(f"{hm} 判定のあるレースすべてに理由", all(r.get("explain") for r in rs), str([(r["venue"], r["rno"]) for r in rs if not r.get("explain")][:5]))
        for r in near:
            x = r.get("explain") or {}
            tag = f"{r['venue']}{r['rno']}R({r['state']},{r.get('skip_kind')})"
            if r["state"] == "bet":
                check(f"{tag} 予想ありの結論", "予想します" in x.get("head", ""), x.get("head"))
            elif r.get("skip_kind") == "conf":
                bad = [c for c in x.get("checks", []) if c["ok"] is False]
                check(f"{tag} 見送りの結論に満たさなかった条件", bool(bad) and "ですが" in x.get("head", "") or "絞り切れず" in x.get("head", ""), x.get("head"))
            if r.get("model") == "main":
                check(f"{tag} 本命の決め手が出ている", bool(x.get("axis", {}).get("plus")), str(x.get("axis")))
                if CFG.get("engine") == "mix" and r.get("engine", "mix") == "mix":
                    check(f"{tag} 決め手は本番の混ぜた形の中身から", x.get("why_src") == "mix" and bool(x.get("models")), str(x.get("why_src")))
                check(f"{tag} 13点の理由・データ比較・展開がそろう", bool(x.get("plan")) and len(x.get("data") or []) == 6 and bool(x.get("tenkai")),
                      str((x.get("plan_error"), x.get("data_error"), x.get("tenkai_error"))))
                if x.get("plan"):
                    check(f"{tag} 13点の合計の確率＝自信度", abs(x["plan"]["total"] - r["conf"]) < 2e-3, f"{x['plan']['total']} vs {r['conf']}")
                tx_ = json.dumps(x, ensure_ascii=False)
                check(f"{tag} 値の抜けがない", all(w_ not in tx_ for w_ in ("None", "nan", "NaN")), "")
                if r.get("select2") and x.get("score"):
                    check(f"{tag} 点数の分解が判定の点数と一致", abs(x["score"]["value"] - r["select2"]["score"]) < 2e-3, f"{x['score']['value']} vs {r['select2']['score']}")
            print("  ", tag, x.get("head"))
            print("     本命", x.get("axis")); print("     相手", x.get("partners")); print("     条件", x.get("checks")); print("     点数", x.get("score")); print("     展開", x.get("tenkai") or x.get("tenkai_error"))
            if len(sample) < 12: sample.append(r)
    # 寄与の合計がモデルの出力と一致するか（理由がモデルの中身そのものであることの確認）
    import features as F
    m = lgb.Booster(model_file=f"{ROOT}/work/{CFG.get('model_file', 'win_model.txt')}")
    fs = getattr(F, CFG.get("feats", "FEATS_V2"))
    Xr = pd.DataFrame(np.random.default_rng(0).normal(size=(30, len(fs))), columns=fs).abs()
    raw = m.predict(Xr, raw_score=True); sh = m.predict(Xr, pred_contrib=True)
    check("寄与の合計＝モデルの出力（30例）", np.allclose(sh.sum(1), raw, atol=1e-6), str(np.abs(sh.sum(1) - raw).max()))
    # 混ぜた形の LightGBM：寄与の合計＝そのモデルの出力（決め手が本番のモデルの中身そのものであることの確認）
    if CFG.get("engine") == "mix":
        import mixmodel as MX
        MM = MX.load(); g0 = MM["gb"][0]; fx0 = g0["fx"]
        Xm = pd.DataFrame(np.random.default_rng(1).normal(size=(30, len(fx0))), columns=fx0).abs()
        raw = g0["win"].predict(Xm, raw_score=True); sh = g0["win"].predict(Xm, pred_contrib=True)
        check("混ぜた形：寄与の合計＝モデルの出力（30例）", np.allclose(np.asarray(sh).sum(1), raw, atol=1e-6), str(np.abs(np.asarray(sh).sum(1) - raw).max()))
    print("SAMPLE_JSON_BEGIN"); print(json.dumps(sample, ensure_ascii=False, default=float)); print("SAMPLE_JSON_END")

print("失敗", len(FAILS), FAILS)
sys.exit(1 if FAILS else 0)
