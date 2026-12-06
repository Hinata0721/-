import unittest

import numpy as np

from prefix_recovery_study import (
    CANDIDATE, LANES, choose_mix, evaluate_pair, fit_leg, fuse, hedge, infer_leg,
    locations, misses, split,
)


class PrefixRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(49)

    def test_split_fuse_and_normalization(self):
        p=self.rng.dirichlet(np.ones(120),size=12)
        chunks=split(p)
        for c in chunks:
            np.testing.assert_allclose(c.sum(axis=-1),1.)
        np.testing.assert_allclose(fuse(chunks),p)

    def test_candidate_addresses_match_120_classes(self):
        for k,(a,b) in enumerate(locations(np.arange(120))):
            np.testing.assert_array_equal(CANDIDATE[k][a,b],LANES[:,k])

    def test_hedge_keeps_unique_13_and_zero_is_top13(self):
        p=self.rng.dirichlet(np.ones(120),size=11)
        np.testing.assert_array_equal(hedge(p,0.,0.),np.argsort(-p,axis=1)[:,:13])
        q = hedge(p,.02,.05)
        self.assertTrue((np.diff(np.sort(q,axis=1),axis=1)>0).all())
        self.assertEqual(q.shape,(11,13))

    def test_high_prefix_bonus_covers_unrepresented_winner(self):
        p=np.zeros((1,120))
        p[0,:13]=.055
        p[0,20:35]=.019
        self.assertFalse((hedge(p,0,0)[0]//20==1).any())
        self.assertTrue((hedge(p,.20,0)[0]//20==1).any())

    def test_choice_strength_uses_only_train_races(self):
        y=np.array([0,0,119])
        a=np.full((3,120),.001)
        b=a.copy()
        a[:,0]=.881;b[:,119]=.881
        z=choose_mix(split(a),split(b),y,np.array([True,True,False]))
        self.assertEqual(z,[1.,1.,1.])

    def test_conditioned_calibration_outputs_valid_probabilities(self):
        n=80
        p=self.rng.dirichlet(np.ones(120),size=n)
        groups=split(p)
        y=self.rng.integers(0,120,n)
        venues=self.rng.integers(1,25,n)
        context=groups[0].max(2).ravel()
        tr=np.arange(n)<65
        for k,c in enumerate(groups):
            l=[np.log(c)]*3
            par,t=locations(y)[k]
            beta=fit_leg(l,par,t,tr,venues,context,k)
            q=infer_leg(l,beta,venues,context,k)
            self.assertEqual(q.shape,c.shape)
            np.testing.assert_allclose(q.sum(axis=-1),1.)

    def test_paired_counts_track_gains_losses_and_prefixes(self):
        a=np.tile(np.arange(13),(4,1))
        b=a.copy()
        b[0,-1]=20;b[3,-1]=30
        y=np.array([20,1,14,12])
        q=evaluate_pair(a,b,y,np.arange(4))
        self.assertEqual(q["gained"],1)
        self.assertEqual(q["lost"],1)
        self.assertEqual(sum(q["cases"].values()),4)
        self.assertEqual(int(misses(a,y)[0]),0)


if __name__=="__main__":
    unittest.main()
