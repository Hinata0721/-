import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from intraday_signal_study import effect, state_as_of, time_audit


class IntradayTest(unittest.TestCase):
    def setup_sample(self):
        r=pd.DataFrame(dict(date=pd.to_datetime(["2026-12-01"]*6+["2026-12-02"]),
                            jcd=[1,1,1,2,1,2,1],minute=[500,530,545,570,575,620,800]))
        p=np.full((len(r),120),1./120)
        y=np.array([0,119,90,20,40,55,77])
        riders=np.tile(np.arange(1,7),(len(r),1))
        riders[4]=[7,8,9,10,11,1]
        return r,p,y,riders

    def test_evidence_starts_only_after_the_lag(self):
        r,p,y,ids=self.setup_sample()
        x,n=state_as_of(r,p,y,ids,45)
        np.testing.assert_array_equal(n,[0,0,1,0,2,1,0])
        self.assertTrue((x[0]==0).all())
        self.assertTrue((x[6]==0).all())
        self.assertTrue((x[4,:5,2:]==0).all())
        self.assertEqual(x[4,5,3],1)

    def test_changing_future_and_current_outcome_cannot_change_features(self):
        r,p,y,ids=self.setup_sample()
        x,_=state_as_of(r,p,y,ids,45)
        for row in range(len(r)):
            z=y.copy()
            z[r.minute>=r.minute[row]]=0
            altered,_=state_as_of(r,p,z,ids,45)
            np.testing.assert_array_equal(altered[row],x[row])

    def test_probabilities_remain_normalized_and_unavailable_case_is_unchanged(self):
        r,p,y,ids=self.setup_sample()
        st,_=state_as_of(r,p,y,ids,45)
        q,_=effect(p,y,st,np.ones(len(y),bool),[0,1,2,3])
        np.testing.assert_allclose(q.sum(1),1.)
        np.testing.assert_allclose(q[[0,1,3,6]],p[[0,1,3,6]])

    def test_log_result_after_next_deadline_is_not_counted_as_available(self):
        d=pd.DataFrame(dict(date=pd.to_datetime(["2026-12-01"]*3),jcd=[1,1,1],
                            rno=[1,2,3],minute=[500,545,570]))
        with tempfile.TemporaryDirectory() as p:
            path=Path(p)
            (path/"2026-12-01.json").write_text(json.dumps({
                "1-1":{"tri":"1-2-3","at":"2026-12-01T09:10:00+09:00"},
                "1-2":{"tri":"1-2-4","at":"2026-12-01T09:15:00"}
            }))
            a=time_audit(path,d,cutoffs=(45,))
        self.assertEqual(a["limits"]["45"],dict(comparisons=2,logged_available=1))


if __name__=="__main__":
    unittest.main()
