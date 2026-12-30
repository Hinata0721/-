"""sim56（横の記録）の小さな確かめ：python src/tests/test_sim56.py（公式への取得なし・書き込みなし）"""
import json, os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); os.environ.setdefault("YOSO_ROOT", ROOT); sys.path.insert(0, ROOT + "/src/scripts")
import sim56 as S

def main():
    M = S.Model(); assert set(M.rc["lines"]) == {"30R", "19R", "13R"}
    rg = np.random.default_rng(0)
    for _ in range(300):   # 金額：13点・合計3,600円・100円単位・最低100円
        p = np.sort(rg.dirichlet(np.ones(13) * .5))[::-1] * .8; s = S.alloc(p, rg.dirichlet(np.ones(13)) * .8, 3, 6); assert len(s) == 13 and sum(s) == 3600 and min(s) >= 100 and all(v % 100 == 0 for v in s)
    U = np.zeros((2, 6, 398), np.float16); j = np.array([1, 24]); t = np.full((2, 6), 4444); a = S.NT.sim_lp(M.nets["t2"], U, j, t, [1, 2], 500); b = S.NT.sim_lp(M.nets["t2"], U, j, t, [1, 2], 500)
    assert (a == b).all() and np.allclose(np.exp(a).sum(1), 1, atol=1e-6)   # 同じレースは何回計算しても同じ・確率の合計1
    assert S.sub_of("カタメン1予") == "カタメン1予選" and S.sub_of("静波まつり選") == "静波まつり選抜" and S.sub_of("予選     進入固定") == "予選" and S.sub_of("一般特選") == "一般特選"
    st = S.FT.State.load(S.W + "/state.npz"); assert st.through >= 20261229
    print("OK sim56", json.dumps(M.rc["thr"]))

if __name__ == "__main__":
    main()
