import unittest

import numpy as np

from deadline_policy_study import outcome, tickets
from ticket_count_frontier import allocation, calibrate_hybrid, hybrid


class TicketCountTest(unittest.TestCase):
    def test_budget_and_ticket_counts(self):
        p=np.random.default_rng(9).dirichlet(np.ones(120),size=40)
        _,_,base=tickets(p)
        q=np.sort(p,axis=1)[:,::-1]
        for k in (9,13,18,30):
            u=allocation(q,base,k)
            self.assertEqual(u.shape,(40,k))
            self.assertTrue((u>=1).all())
            np.testing.assert_array_equal(u.sum(axis=1),base.sum(axis=1))
        np.testing.assert_array_equal(allocation(q,base,13),base)

    def test_hybrid_can_fall_back_to_unchanged_when_it_cannot_preserve_hits(self):
        ix=np.arange(4)
        risk=np.array([.1,.2,.3,.4])
        orig=(np.ones(4,dtype=bool),np.full(4,900),np.full(4,1000))
        short=(np.zeros(4,dtype=bool),np.zeros(4),np.full(4,500))
        best,_=calibrate_hybrid(ix,risk,orig,short,1)
        self.assertIsNone(best["threshold"])
        mask,result=hybrid(None,risk,orig,short)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(result[0],orig[0])

    def test_top9_subsets_and_lost_hit_count(self):
        p=np.tile(np.arange(120,0,-1)/7260,(4,1))
        top,_,base=tickets(p)
        y=np.array([8,9,12,13])
        h13,_,_=outcome(top,base,y,np.ones(4))
        h9,_,_=outcome(top[:,:9],base[:,:9],y,np.ones(4))
        np.testing.assert_array_equal(h13,[True,True,True,False])
        np.testing.assert_array_equal(h9,[True,False,False,False])


if __name__=="__main__":
    unittest.main()
