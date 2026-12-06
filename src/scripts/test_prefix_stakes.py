import unittest

import numpy as np
import pandas as pd

from deadline_policy_study import tickets
from prefix_stakes_study import design, tilted


class PrefixStakesTest(unittest.TestCase):
    def test_unchanged_total_and_all_13_positive(self):
        p=np.random.default_rng(3).dirichlet(np.ones(120),size=35)
        top,ps,units=tickets(p)
        out=tilted(ps,np.random.default_rng(8).normal(size=ps.shape),units,1.5)
        np.testing.assert_array_equal(out.sum(1),units.sum(1))
        self.assertEqual(out.shape,top.shape)
        self.assertTrue((out>=1).all())

    def test_invariant_to_uniform_return_offset(self):
        p=np.random.default_rng(2).dirichlet(np.ones(120),size=8)
        _,ps,units=tickets(p)
        x=np.random.default_rng(2).normal(size=ps.shape)
        np.testing.assert_array_equal(tilted(ps,x,units,1.5),tilted(ps,x+28,units,1.5))

    def test_features_of_one_ticket_independent_of_other_requested_tickets(self):
        p=np.random.default_rng(7).dirichlet(np.ones(120),size=8)
        top,_,_=tickets(p)
        r=pd.DataFrame(dict(jcd=3,rno=np.arange(1,9),minute=np.arange(700,708)))
        a=design(top,p,p,p,r)
        b=design(top[:,3,None],p,p,p,r)
        np.testing.assert_array_equal(a[:,3,:],b[:,0,:])


if __name__=="__main__":
    unittest.main()
