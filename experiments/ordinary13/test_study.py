import unittest
from datetime import datetime, timedelta

import numpy as np

from common import COMBOS
from logs import JST, finish_bound
from models import conditional, design, ranked
from study import compare, diagnose, paired


class ReplayTest(unittest.TestCase):
    def test_completion_minute_is_an_upper_bound(self):
        day = "2026-12-08"
        start = datetime(2026, 12, 8, 12, tzinfo=JST)
        end = start + timedelta(minutes=2)
        row = {"day": day, "at": (start + timedelta(seconds=10)).isoformat()}
        self.assertEqual(finish_bound(row, {day: [(start, end, "success")]}), end)
        self.assertIsNone(finish_bound(row, {day: [(start, end, "failure")]}))
        self.assertIsNone(finish_bound(row, {day: [(start, end, "success")]*2}))

    def test_miss_uses_all_prefixes_in_order(self):
        tickets = ["1-2-3", "4-5-6"]
        self.assertEqual([diagnose(tickets, c) for c in ("6-5-4", "4-6-5", "4-5-1", "4-5-6")],
                         ["head_absent", "second_absent", "third_absent", "hit"])

    def test_equal_strength_and_fallback(self):
        card = {i: [1]*6 for i in range(1,7)}
        weights = [np.zeros(design(card, s).shape[-1]) for s in range(3)]
        p = conditional(card, weights)
        np.testing.assert_allclose(p, np.full(120, 1/120))
        row = {"combos": list(COMBOS[:13]), "shadow": {"probs18": [.03]*18, "combos18": COMBOS[:18]}}
        self.assertEqual(ranked(row, None, .75), row["combos"])
        self.assertEqual(ranked(row, p, .25), row["combos"])

    def test_outlier_removal_keeps_the_two_cohorts_paired(self):
        a, b = list(COMBOS[:13]), list(COMBOS[1:14])
        meta = {"state":"skip", "at":"", "model":"main"}
        rows = [compare(a,b,("2026-12-08",1,i),meta,result)
                for i,result in enumerate([(a[0],8000),(b[-1],5500),(a[1],500)])]
        summary = paired(rows)
        t = summary["common_max"]
        self.assertEqual((t["site"]["n"],t["challenger"]["n"]), (2,2))
        self.assertEqual((t["site"]["returned"],t["challenger"]["returned"]), (500,6000))
        self.assertEqual(summary["own_max"]["challenger"]["returned"], 500)


if __name__ == "__main__":
    unittest.main()
