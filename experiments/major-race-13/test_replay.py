import importlib.util
import unittest
from pathlib import Path

import numpy as np

spec=importlib.util.spec_from_file_location("major13",Path(__file__).with_name("replay.py"))
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class ReplayTest(unittest.TestCase):
    def test_all_ordered_triples(self):
        self.assertEqual(len(m.INDEX),120)
        self.assertTrue(all(len(set(x))==3 for x in m.INDEX))
        p=m.probabilities(np.zeros((3,1,6)))
        np.testing.assert_allclose(p,1/120)

    def test_order_and_13_boundary(self):
        p=np.arange(120,0,-1,dtype=float)[None,:]
        p/=p.sum()
        for rank,expected in [(12,True),(13,False)]:
            x={"finish":"-".join(str(n+1) for n in m.TRI[rank]),"payout":1234}
            hit,_,amt=m.evaluate([x],p)
            self.assertEqual(hit.item(),expected)
            self.assertEqual(amt.item(),1234 if expected else 0)

    def test_ignores_unverified_same_day_inputs(self):
        base={"grade":"SG","phase":"trial2","tag":"GP_MAIN","jcd":24,
              "b":[{"lane":i,"f":[{"natw":.5},{"motor2":.4},{"past_st":.16},
                  {"trial_position_proxy":1.},{"ex_hist":2.}]} for i in range(1,7)]}
        x=m.feature_rows(base,4)
        base["ex_weather"]=[10,12]
        base["b"][0]["f"][4]["ex_hist"]=3.
        self.assertEqual(x,m.feature_rows(base,4))
        self.assertNotIn("ex_hist",x[0])

if __name__=="__main__":
    unittest.main()
