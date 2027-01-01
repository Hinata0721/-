"""新モデルを本番に使う切り替え（engine_config の switch4）の小さな確かめ：python src/tests/test_sim56_prod.py（公式への取得なし・書き込みなし）"""
import copy, json, os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); os.environ.setdefault("YOSO_ROOT", ROOT); sys.path.insert(0, ROOT + "/src/scripts")
import engine_switch as E, explain as X, sim56 as S, sim56_prod as P
from model import PERMS

def main():
    assert [tuple(int(v) for v in p) for p in PERMS] == [tuple(int(v) for v in p) for p in S.FT.P]   # 120通りの並びが本番と新モデルで同じ
    C = json.load(open(ROOT + "/work/engine_config.json", encoding="utf-8")); sw = C.get("switch4")
    if sw:
        a = E.apply(copy.deepcopy(C), sw["from"]); p = a["prod56"]; assert p["model"] in ("v3", "v4") and p["stake"] in ("even", "tilt") and a["version"] == sw["set"]["version"] and a["budget"] == 3600 and a["N"] == 13
        rc = json.load(open(ROOT + "/work/sim56/" + ("b/" if p["model"] == "v4" else "") + "recipe.json", encoding="utf-8")); assert abs(a["thr56"] - rc["thr"][rc["lines"][p["line"]]]) < 1e-12   # ページに出す基準＝実際に使う線
        for f in a["bt_files"].values(): assert os.path.exists(f"{ROOT}/work/{f}"), f
        b = E.apply(copy.deepcopy(C), "2027-01-01"); assert sw["from"] <= "2027-01-01" or "prod56" not in b   # 前の日は今までのまま
        d = copy.deepcopy(C); d.pop("switch4"); d = E.apply(d, sw["from"]); assert "prod56" not in d and d["version"] == "2.4" and d["prod25"]   # 消せば25R線に戻る
    rg = np.random.default_rng(1); o = P.Prod.__new__(P.Prod); o.used = 0.; o.conf = dict(stake="even"); o.ver = "v3"; o.bad = {(1, 2): "展示タイムが6艇そろわない"}; o.by = {(1, 1): 0}; o.thr = .7
    base = rg.dirichlet(np.ones(120) * .3)
    class M:   # 網の代わり
        rc = dict(w=[.1, .9], a=3, b=6)
        def probs(s, *a): x = np.log(rg.dirichlet(np.ones(120) * .3) + 1e-9); return x[None], rg.dirichlet(np.ones(120))[None]
    o.M = M(); o.rt = None; o.draws = 10; o.U = np.zeros((1, 6, 398)); o.ok = [({}, 0)]; o.D = dict(day=20270102, jcd=np.array([1]), rid=np.zeros((1, 6), int))
    for st in ("even", "tilt"):
        o.conf = dict(stake=st); r = o.race((1, 1), base); assert len(r["order"]) == 13 and sum(r["stake"]) == 3600 and min(r["stake"]) >= 100 and abs(sum(r["q"][v] for v in r["order"]) - r["conf"]) < 1e-9 and list(r["order"]) == sorted(r["order"], key=lambda v: -r["q"][v])
    for key, b in (((1, 2), base), ((9, 9), base), ((1, 1), base * np.nan), ((1, 1), base[:5])):   # 使えない時は必ず例外（→ 本番は25R線のまま）
        try: o.race(key, b)
        except Exception: continue
        raise AssertionError(key)
    assert "given" in X.STAKE_TXT
    print("OK sim56_prod", (sw or {}).get("from"))

if __name__ == "__main__":
    main()
