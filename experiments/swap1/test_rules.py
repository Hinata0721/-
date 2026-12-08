import sys
import unittest
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "ordinary13")]
import rules  # noqa: E402
from common import COMBOS, INDEX  # noqa: E402

SITE = ["1-2-3", "1-3-2", "1-2-4", "1-3-4", "1-4-2", "1-2-5", "1-4-3", "1-3-5",
        "2-1-3", "1-5-2", "1-2-6", "2-1-4", "1-6-2"]


def market(boost):
    m = np.full(len(COMBOS), 1.0)
    for c, v in boost.items():
        m[INDEX[c]] = v
    return m / m.sum()


class Rules(unittest.TestCase):
    def test_no_market_keeps_site(self):
        for plan in ("head", "third"):
            self.assertEqual(rules.apply(plan, SITE, None)[:2], (SITE, False))

    def test_head_inserts_missing_head(self):
        m = market({"4-1-2": 40, "4-1-3": 20, "4-2-1": 20})
        new, ok, pin, pout, w = rules.apply("head", SITE, m)
        self.assertTrue(ok)
        self.assertEqual(pin, "4-1-2")
        self.assertEqual(new[:8], SITE[:8])
        self.assertIn(pout, SITE[8:])
        self.assertEqual(len(set(new)), 13)
        self.assertGreaterEqual(w, 0.15)

    def test_head_weak_signal_keeps_site(self):
        self.assertFalse(rules.apply("head", SITE, market({}))[1])

    def test_third_keeps_top_pair(self):
        m = market({"1-2-6": 1, "1-3-6": 30})
        new, ok, pin, pout, _ = rules.apply("third", SITE, m)
        self.assertTrue(ok)
        self.assertEqual(pin, "1-3-6")
        self.assertEqual(new[:8], SITE[:8])


if __name__ == "__main__":
    unittest.main()
