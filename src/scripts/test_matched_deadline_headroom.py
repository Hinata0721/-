import unittest

import numpy as np

from matched_deadline_headroom import day_matched, filling_ceiling, swaps


class MatchedHeadroomTest(unittest.TestCase):
    def test_matches_daily_counts_not_global_top_scores(self):
        q=np.array([.85,.9,.95,.1,.2,.3,.4])
        days=np.array([0,0,0,1,1,1,2])
        selected=np.array([0,1,3])
        np.testing.assert_array_equal(day_matched(q,days,selected),[2,1,5])

    def test_swaps_preserve_shared_rows(self):
        h=np.array([1,0,1,1])
        r=np.array([900,0,500,1200])
        c=np.array([1000,1000,1000,1100])
        a=swaps([0,1],[0,3],h,r,c)
        self.assertEqual(a["swaps"],1)
        self.assertEqual(a["net_hit"],1)
        self.assertEqual(a["return_delta"],1200)
        self.assertEqual(a["stake_delta"],100)

    def test_empty_daily_slots_are_not_existing_hits(self):
        a=filling_ceiling(11371,9006,656)
        self.assertEqual(a["vacant"],437)
        self.assertEqual(a["extra_hits_still_needed"],830)
        self.assertAlmostEqual(a["hit_rate_if_all_extra_hit"],9443/11808)


if __name__=="__main__":
    unittest.main()
