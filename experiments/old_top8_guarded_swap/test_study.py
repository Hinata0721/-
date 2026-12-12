import unittest
from itertools import permutations
from study import disclosed, evaluate, propose

P=lambda a,b,c:f"{a}-{b}-{c}"

class Test(unittest.TestCase):
    def setUp(self):
        self.current = [P(*x) for x in list(permutations(range(1,7),3))[:13]]
        self.candidate = "1-4-6"
        self.current[self.current.index(self.candidate)] = "1-5-3"
        # Force an eligible tail omission while a matching pair survives.
        self.old = [self.candidate] + self.current[:11] + [self.current[12]]

    def test_replacement_and_invariants(self):
        out=propose(self.current,self.old)
        self.assertEqual(out[:8],self.current[:8])
        self.assertEqual(len(set(out)),13)
        self.assertIn(self.candidate,out)
        self.assertEqual(len(set(out)-set(self.current)),1)
        self.assertEqual({s[:3] for s in out},{s[:3] for s in self.current})

    def test_malformed_and_new_pair(self):
        self.assertEqual(self.current,propose(self.current,None))
        self.assertEqual(self.current,propose(self.current,["6-5-4"]+self.current[:12]))

    def test_late_release_rejected(self):
        m={"day":"2026-12-10","jcd":1,"rno":1,"verified_at":"2026-12-10T01:55:01Z"}
        src=[dict(m,at="2026-12-10T10:52:00+09:00")]
        det={"at":src[0]["at"],"deadline":"11:00"}
        with self.assertRaisesRegex(ValueError,"invalid cutoff"):
            list(disclosed(src,[(m,det)]))

    def test_paired_sensitivity(self):
        rows=[{"key":["2026-12-10",1,i],"state":"bet","base":self.current,
               "candidate":propose(self.current,self.old),"old_available":True} for i in (1,2)]
        settle=[dict(day="2026-12-10",jcd=1,rno=i,tri_pay=p,result=x) for i,p,x in
                [(1,2300,self.candidate),(2,1400,self.current[0])]]
        rec=evaluate(rows,settle)["recommended"]
        self.assertEqual(rec["all"]["gained"],1)
        self.assertEqual(rec["all"]["lost"],0)
        self.assertEqual(rec["without_largest"]["base"]["hits"],1)
        self.assertEqual(rec["without_largest"]["candidate"]["hits"],1)

if __name__=="__main__":
    unittest.main()
