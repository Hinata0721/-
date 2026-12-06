import unittest

import numpy as np
import pandas as pd
from scipy.special import softmax

from entry_propensity_study import COURSES, INDICATORS, assignment_logits, entry_priors, forecast, prior_counts


class EntryPropensityTest(unittest.TestCase):
    def test_assignments_are_exactly_distinct_and_marginals_doubly_stochastic(self):
        rng=np.random.default_rng(13)
        a=rng.dirichlet(np.ones(6),size=(5,6))
        x=softmax(assignment_logits(a),axis=1)
        self.assertEqual(len({tuple(c) for c in COURSES}),720)
        self.assertEqual(tuple(COURSES[0]),tuple(range(6)))
        m=(x@INDICATORS).reshape(-1,6,6)
        np.testing.assert_allclose(m.sum(1),1.)
        np.testing.assert_allclose(m.sum(2),1.)
        p,q=forecast(a,.6)
        self.assertEqual(p.shape,(5,6,12))
        self.assertTrue(np.isfinite(p).all() and ((q>=0)&(q<=1)).all())

    def test_history_excludes_current_day_and_year_old_evidence(self):
        query=pd.DataFrame(dict(date=pd.to_datetime(["2026-12-03","2026-12-04"])))
        r=np.tile(np.arange(101,107),(len(query),1))
        past=pd.DataFrame(dict(date=pd.to_datetime(["2025-11-12","2026-12-02","2026-12-03"]),
                               toban=[102]*3,lane=[2]*3,course=[3,1,6]))
        hist=prior_counts(past)
        q=entry_priors(query,r,hist)
        q1=entry_priors(query,r,prior_counts(past.iloc[1:2]))
        np.testing.assert_allclose(q[0],q1[0])
        self.assertGreater(q[1,1,5],q[0,1,5])

    def test_concentrated_prior_prefers_matching_course_order(self):
        p=.01*np.ones((1,6,6))
        order=[1,0,2,3,4,5]
        p[0,np.arange(6),order]=.95
        state=COURSES[assignment_logits(p).argmax(axis=1)[0]]
        np.testing.assert_array_equal(state,order)


if __name__=="__main__":
    unittest.main()
