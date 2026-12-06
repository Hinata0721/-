import unittest

import numpy as np
import torch

from residual_trifecta_study import TripletCorrection, apply_delta, design


class ResidualTests(unittest.TestCase):
    def test_zero_is_exactly_incumbent_and_nonzero_can_change_picks(self):
        p=np.full((1,120),1/120)
        diff=np.zeros_like(p)
        diff[0,20]=2
        np.testing.assert_array_equal(apply_delta(p,diff,0),p)
        q=apply_delta(p,diff,1)
        self.assertEqual(q[0].argmax(),20)
        self.assertAlmostEqual(q[0].sum(),1.)

    def test_initial_ranker_leaves_all_tickets_untouched(self):
        p=np.full((2,3,120),1/120,dtype=np.float32)
        boats=np.ones((2,6,7),dtype=np.float32)
        x=design(p,boats)
        self.assertEqual(x.shape,(2,120,33))
        model=TripletCorrection(x.shape[-1])
        with torch.inference_mode():
            np.testing.assert_array_equal(model.correction(torch.from_numpy(x)).numpy(),np.zeros((2,120)))


if __name__=="__main__":
    unittest.main()
