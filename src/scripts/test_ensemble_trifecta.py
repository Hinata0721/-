import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble_trifecta_study import fit_gate, gate_predict, mix_two_new_then_current
from exhibition_trifecta_pilot import correction_features, fit_correction, pick_snapshots, run_pilot


class EnsembleTests(unittest.TestCase):
    def test_combines_both_challengers_before_the_incumbent(self):
        p = np.array([[[.6,.4],[.2,.8],[.1,.9]]])
        np.testing.assert_allclose(mix_two_new_then_current(p, .25, .5), [[.4875,.5125]])
        np.testing.assert_array_equal(mix_two_new_then_current(p, 0, .25), p[:,0])

    def test_adaptive_probabilities_and_learning(self):
        p = np.full((120,3,120), .3/119)
        labels = np.arange(120)
        p[np.arange(120),0,(labels+1)%120] = .7
        p[np.arange(120),1,labels] = .7
        p[np.arange(120),2,(labels+2)%120] = .7
        state=fit_gate(p,labels)
        q=gate_predict(p,state,1)
        np.testing.assert_allclose(q.sum(axis=1), 1)
        self.assertTrue(np.all(q[np.arange(120),labels] > p[np.arange(120),0,labels]))
        np.testing.assert_array_equal(gate_predict(p,state,0), p[:,0])


class ExhibitionTests(unittest.TestCase):
    def test_uses_latest_eligible_six_lane_snapshot(self):
        def row(at, incomplete=False):
            st={str(i):dict(course=i,st=.10) for i in range(1,7-(1 if incomplete else 0))}
            return dict(day="2026-12-02",jcd=1,rno=1,at=at,deadline="10:30",beforeinfo=dict(
                st=st,boats={str(i):dict(ex_time=6.80) for i in range(1,7)},weather=dict(wind=3,wave=3)))
        with tempfile.TemporaryDirectory() as root:
            f=Path(root)/"2026"/"12"/"20261202.jsonl.gz"
            f.parent.mkdir(parents=True)
            with gzip.open(f,"wt") as out:
                for r in (row("10:28"),row("10:10"),row("10:23"),row("10:25",True),row("10:30")):
                    out.write(json.dumps(r)+"\n")
            s=pick_snapshots(root,"2026-12-02","2026-12-02")
            self.assertEqual(s[("2026-12-02",1,1)][0], 10*60+23)

    def test_correction_features_use_ranked_tickets_and_zero_neutral(self):
        ex=np.stack((np.arange(1,7),np.full(6,.1)),axis=1)[None]
        x=correction_features(ex)
        self.assertEqual(x.shape,(1,120,9))
        np.testing.assert_allclose(x,0,atol=1e-12)
        np.testing.assert_allclose(fit_correction(np.full((1,120),1/120),x,[0]),0,atol=1e-12)

    def test_pilot_compares_same_eighteen(self):
        races=pd.DataFrame(dict(date=pd.to_datetime(["2026-12-02"]*20+["2026-12-03"]*20),
                                wind=3,tri="1-2-3",tri_pay=1000))
        ex=np.tile(np.stack((np.arange(1,7),np.full(6,.1)),axis=1),(40,1,1))
        q=run_pilot(races,np.full((40,120),1/120),ex,10)
        self.assertEqual(q["pooled"]["baseline"],q["pooled"]["exhibition"])
        self.assertEqual(q["pooled"]["baseline"]["n"],18)


if __name__ == "__main__":
    unittest.main()
