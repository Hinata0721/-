import unittest

import numpy as np

from published_schedule_capacity import apply_thresholds, center_grid, empirical, schedule_thresholds


class ScheduledCapacityTest(unittest.TestCase):
    def test_expectation_accounts_for_unavailable_races(self):
        d=empirical([0,.8])
        np.testing.assert_allclose(center_grid(d,np.array([0.,.3,.8,.9])),[.4,.25,0.,0.])

    def test_known_future_opportunity_has_reservation_value(self):
        draws=[empirical([.5]),empirical([.9])]
        t=schedule_thresholds(draws,floor=0.,cap=1)
        self.assertAlmostEqual(t[0,1],.9)
        np.testing.assert_array_equal(apply_thresholds([.5,.9],t,1),[1])

    def test_future_observation_cannot_change_already_seen_decision(self):
        draws=[empirical([0,.8])]*4
        t=schedule_thresholds(draws,floor=.4,cap=1)
        a=apply_thresholds([.95,.1,.2,.2],t,1)
        b=apply_thresholds([.95,.99,.99,.99],t,1)
        np.testing.assert_array_equal(a,[0])
        np.testing.assert_array_equal(b,[0])

    def test_current_observation_can_be_absent(self):
        t=schedule_thresholds([empirical([.5])]*5,floor=.2,cap=2)
        picks=apply_thresholds([np.nan,1.,1.,1.,1.],t,2)
        np.testing.assert_array_equal(picks,[1,2])


if __name__=="__main__":
    unittest.main()
