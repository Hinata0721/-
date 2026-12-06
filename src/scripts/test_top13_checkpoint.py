import unittest

import numpy as np

from top13_checkpoint_study import argchoices, features, score_grad


class CheckpointChoiceTest(unittest.TestCase):
    def test_smooth_top13_gradient_matches_finite_difference(self):
        rng=np.random.default_rng(121)
        z=rng.normal(size=(2,120))
        y=np.array([10,63])
        _,g=score_grad(z,y)
        for i,j in ((0,10),(1,63),(0,55),(0,25),(1,0)):
            step=np.zeros_like(z); step[i,j]=1e-5
            lap=(score_grad(z+step,y)[0]-score_grad(z-step,y)[0])/(2e-5)
            self.assertAlmostEqual(lap,g[i,j],places=7)
        np.testing.assert_allclose(g.sum(1),0.,atol=1e-12)

    def test_checkpoint_cannot_trade_through_floor_or_reduce_hits(self):
        ref=dict(hits=90,roi=.88)
        runs=[dict(epoch=1,nll=.11,metrics=dict(hits=110,roi=.87)),
              dict(epoch=2,nll=.12,metrics=dict(hits=100,roi=.88)),
              dict(epoch=3,nll=.15,metrics=dict(hits=88,roi=.99))]
        self.assertEqual(argchoices(runs,ref),(1,2))
        self.assertEqual(argchoices(runs,dict(hits=120,roi=.88)),(1,0))

    def test_identical_models_have_no_source_disagreement(self):
        p=np.random.default_rng(83).dirichlet(np.ones(120),size=8)
        f=features(p,p,p)
        np.testing.assert_allclose(f[:,:,[1,3,5,7,9]],0)
        self.assertEqual(f.shape,(8,120,16))


if __name__=="__main__":
    unittest.main()
