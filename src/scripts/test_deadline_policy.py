import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from deadline_live_audit import eligible, last_log, lead_seconds, miss_stage
from deadline_policy_study import COMBOS, all_races, make_progress, minutes, realloc, replay, rolling_percentile, tickets


class DeadlinePolicyTest(unittest.TestCase):
    def test_high_future_scores_cannot_change_previous_decisions(self):
        rng=np.random.default_rng(68)
        q=rng.uniform(.5,.9,70)
        p=np.linspace(0,1,70)
        d=np.repeat([0,1],35)
        orig=replay(q,d,p,.7,.08,.02)
        for end in (18,34,51,65):
            prefix=replay(q[:end],d[:end],p[:end],.7,.08,.02)
            np.testing.assert_array_equal(prefix,orig[orig<end])

    def test_cap_and_daily_reset(self):
        q=np.ones(80)
        d=np.repeat([3,4],40)
        result=replay(q,d,np.ones(80),.5,.02,.02)
        np.testing.assert_array_equal(result,np.r_[np.arange(18),np.arange(40,58)])

    def test_pacing_progress_uses_earlier_distribution_only(self):
        earlier=pd.DataFrame(dict(minute=[500,600,600,800]))
        future=pd.DataFrame(dict(minute=[500,700,780]))
        np.testing.assert_allclose(make_progress(earlier,future),[.25,.75,.75])

    def test_rolling_scores_ignore_all_same_and_future_races(self):
        days=pd.date_range("2026-01-01",periods=32).to_numpy().repeat(2)
        score=np.tile([.1,.3],32)
        r=rolling_percentile(score,days)
        another=score.copy()
        another[45:]=.9
        g=rolling_percentile(another,days)
        np.testing.assert_allclose(r[:45],g[:45])
        expected=(44+.5)/45
        self.assertAlmostEqual(g[45],expected)
        self.assertAlmostEqual(r[44],g[44])

    def test_reallocation_preserves_cost_and_positive_stakes(self):
        p=np.random.default_rng(1).dirichlet(np.ones(120),size=15)
        top,s,u=tickets(p)
        for power in (.5,1.,2.,3.):
            a=realloc(s,u,power)
            np.testing.assert_array_equal(a.sum(1),u.sum(1))
            self.assertTrue((a>=1).all())
            self.assertEqual(a.shape,top.shape)

    def test_deadline_parser_is_strict(self):
        out=minutes(pd.Series(["08:30","24:00","08:61","8:59","xx",None]))
        self.assertEqual(out.iloc[0],510.)
        self.assertEqual(out.iloc[3],539.)
        self.assertEqual(out.isna().sum(),4)

    def test_live_lead_and_record_selection(self):
        a=dict(day="2026-12-05",jcd=4,rno=8,deadline="16:20",engine="mix",version="2.1")
        d=[dict(a,at="2026-12-05T16:14:40+09:00"),dict(a,at="2026-12-05T16:20:00+09:00"),
           dict(a,at="2026-12-05T16:19:50+09:00"),dict(a,at="2026-12-04T16:19:51+09:00")]
        self.assertIsNone(lead_seconds(dict(a,at="2026-12-05T16:19:50")))
        self.assertIsNone(lead_seconds(d[-1]))
        self.assertEqual(lead_seconds(d[0]),320.)
        self.assertEqual(next(iter(last_log(map(json.dumps,d),a["day"],a["day"],300).values())),d[0])
        self.assertEqual(next(iter(last_log(map(json.dumps,d),a["day"],a["day"],0).values())),d[2])

    def test_wind_and_ticket_format_required(self):
        a=dict(evidence=dict(complete=True),wx=dict(wind=4),combos=COMBOS[:13])
        self.assertTrue(eligible(a))
        self.assertFalse(eligible(dict(a,wx=dict(wind=5))))
        self.assertFalse(eligible(dict(a,combos=COMBOS[:12]+COMBOS[:1])))
        self.assertFalse(eligible(dict(a,evidence={})))

    def test_miss_buckets(self):
        self.assertEqual(miss_stage(COMBOS[0],COMBOS[:13],COMBOS[:18]),"hit")
        self.assertEqual(miss_stage(COMBOS[16],COMBOS[:13],COMBOS[:18]),"rank_14_to_18")
        self.assertEqual(miss_stage(COMBOS[23],COMBOS[:13],COMBOS[:18]),"winner_absent")


if __name__=="__main__":
    unittest.main()
