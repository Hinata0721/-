import itertools
import unittest

import numpy as np
import torch

import conditional_backtest as bt
from exhibition_neighbors_study import neighbor_features
from interaction_ranking_study import InteractionPL, blend, paired_interval, pl_logp


class InteractionRankingTest(unittest.TestCase):
    def setUp(self):
        self.perms = torch.as_tensor(bt.PERMS, dtype=torch.long)

    def test_uniform_and_normalized(self):
        p = pl_logp(torch.zeros(2,4,6),torch.randn(2,4),self.perms).exp()
        torch.testing.assert_close(p,torch.full_like(p,1/120))

    def test_likelihood_matches_exhaustive_scores_and_gradient_is_finite(self):
        s = torch.randn(6,4,6,requires_grad=True)
        w = torch.randn(6,4,requires_grad=True)
        labels = torch.tensor([0,20,40,60,80,119])
        exhaustive = pl_logp(s,w,self.perms)
        targeted = pl_logp(s,w,self.perms[labels][:,None]).squeeze(-1)
        torch.testing.assert_close(targeted,exhaustive[torch.arange(6),labels])
        torch.testing.assert_close(exhaustive.exp().sum(-1),torch.ones(6))
        (-targeted.mean()).backward()
        self.assertTrue(s.grad.isfinite().all() and w.grad.isfinite().all())

    def test_against_direct_probability(self):
        ability = np.array([2.,4.,1.,6.,8.,3.])
        scores = torch.as_tensor(np.log(ability))[None,None,:]
        expected = [ability[a]/sum(ability)*ability[b]/(sum(ability)-ability[a])*
                    ability[c]/(sum(ability)-ability[a]-ability[b])
                    for a,b,c in itertools.permutations(range(6),3)]
        np.testing.assert_allclose(pl_logp(scores,torch.zeros(1,1),self.perms).exp()[0],expected)

    def test_permuting_boats_relabels_probabilities(self):
        torch.manual_seed(2)
        model = InteractionPL(5,20).eval()
        x = torch.randn(2,6,5)
        ids = torch.arange(12).reshape(2,6)
        order = torch.tensor([5,3,4,1,0,2])
        lookup = {tuple(a):i for i,a in enumerate(bt.PERMS)}
        pick = [lookup[tuple(a)] for a in order[self.perms].tolist()]
        with torch.inference_mode():
            torch.testing.assert_close(model(x[:,order],ids[:,order]),model(x,ids)[:,pick])

    def test_blend_endpoints(self):
        self.assertEqual(float(blend(np.array([.25]),np.array([.75]),0)[0]),.25)
        self.assertEqual(float(blend(np.array([.25]),np.array([.75]),1)[0]),.75)

    def test_paired_interval_zero_for_identical(self):
        import pandas as pd
        t = pd.DataFrame(dict(baseline_hit=[14,12],candidate_hit=[14,12],n=[18,18],
                              baseline_pay=[1000,700],candidate_pay=[1000,700],
                              baseline_cost=[2000,1800],candidate_cost=[2000,1800]))
        result = paired_interval(t)
        self.assertEqual(result["point"],[0.,0.])
        self.assertEqual(result["interval"],[[0.,0.],[0.,0.]])

    def test_neighbors_from_entry_not_lane(self):
        s = np.array([[[1,.20],[4,.18],[3,.09],[2,.15],[5,.29],[6,.28]]])
        f = neighbor_features(s)
        self.assertEqual(f.shape,(1,120,15))
        # Lane 1's outside neighbor is lane 4, not lane 2. With (1,4,3) ordered,
        # 1's outside gap is -0.5, 4 changed course, and lane 1–4 are adjacent.
        i = np.flatnonzero((bt.PERMS==[0,3,2]).all(axis=1))[0]
        np.testing.assert_allclose(f[0,i,[0,1,5,9,10]], [0,-.5,1,1,-.5])

    def test_invalid_exhibition_course(self):
        with self.assertRaises(ValueError):
            neighbor_features(np.ones((1,6,2)))


if __name__=="__main__":
    unittest.main()
