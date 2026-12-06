import unittest

import numpy as np
import pandas as pd
import torch

from scenario_trifecta_study import ScenarioModel, at_volume, style_ledger, style_lookup


class TacticsTests(unittest.TestCase):
    def test_counters_use_only_prior_days_and_assigned_course(self):
        when=pd.to_datetime(["2025-01-01","2025-01-02"])
        r=pd.DataFrame(dict(date=when,jcd=[1,1],rno=[1,1],kimarite=["逃げ","まくり"]))
        b=r.drop(columns="kimarite").assign(toban=[10,10],course=[1.,1.],
                                            finish=[1,1],st_race=[.12,.05])
        l=style_ledger(b,r)
        q=style_lookup(l,pd.to_datetime(["2025-01-01","2025-01-02","2025-01-03"]),
                       np.array([[10,11,12,13,14,15]]*3))
        self.assertAlmostEqual(q[0,0,0],.8/20)
        self.assertAlmostEqual(q[1,0,0],1.8/21)
        self.assertAlmostEqual(q[1,0,2],.75/21)  # today's attack must not appear yet
        self.assertAlmostEqual(q[2,0,2],1.75/22)

    def test_new_racer_starts_at_prior(self):
        r=pd.DataFrame(dict(date=pd.to_datetime(["2025-01-01"]),jcd=[1],rno=[1],kimarite=["差し"]))
        b=r.drop(columns="kimarite").assign(toban=[10],course=[2.],finish=[1],st_race=[.12])
        l=style_ledger(b,r)
        q=style_lookup(l,pd.to_datetime(["2025-01-02"]),np.array([[11,12,13,14,15,16]]))
        np.testing.assert_allclose(q[0,:,0],.8/20)
        np.testing.assert_equal(q[0,:,5],0)
        np.testing.assert_allclose(q[0,:,4],.045)

    def test_scenario_inference_starts_at_incumbent_and_has_no_result_input(self):
        m=ScenarioModel(13)
        z,scenario=m(torch.ones(2,6,13),torch.full((2,120),-5.))
        self.assertEqual(z.shape,(2,120))
        self.assertEqual(scenario.shape,(2,4))
        np.testing.assert_equal(z.detach().numpy(),0)

    def test_volume_is_daily_not_global(self):
        r=pd.DataFrame(dict(date=pd.to_datetime(["2025-01-01"]*8+["2025-01-02"]*6),tri_pay=1000))
        p=np.full((len(r),120),1/120)
        s=at_volume(r,np.zeros(len(r),int),p,2,4)
        self.assertEqual(s["n"],8)
        self.assertEqual(s["hits"],8)
        self.assertEqual(s["per_day"],4)
        self.assertEqual(s["spent"],8*13*300)


if __name__=="__main__":
    unittest.main()
