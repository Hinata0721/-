import unittest
import numpy as np
from model import (TRIPLES, CODES, TEXT, bands, features, fit, labels,
                   logits, normalize, predict)
from study import day_picks, evaluate, latest, released, valid
from train import reference_pool


class Distribution(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.x = rng.normal(size=(20, 6, 4))
        self.m = fit(self.x, CODES[:, 3], steps=5)

    def test_exact_factorization(self):
        self.assertEqual(len(set(TEXT)), 120)
        s, o = labels(CODES.ravel())
        np.testing.assert_array_equal(s * 6 + o, np.arange(120))
        a, b = logits(self.m, self.x)
        p = predict(self.m, self.x).reshape(-1, 20, 6)
        np.testing.assert_allclose(p.sum(axis=2), normalize(a))
        np.testing.assert_allclose(p / p.sum(axis=2, keepdims=True), normalize(b))
        np.testing.assert_allclose(p.sum(axis=(1, 2)), 1)
        # Verify position of first/second coefficients for a nontrivial ordering.
        u = self.x @ np.array(self.m["beta"])
        i, j, _ = TRIPLES[7, 3]
        np.testing.assert_allclose(b[:, 7, 3], u[:, i, 1] + u[:, j, 2] + self.m["order_bias"][7][3])

    def test_rank_bands_and_ties(self):
        p = np.ones((1, 120)) / 120
        b = bands(p)[0]
        self.assertEqual(list(map(len, b.values())), [3, 5, 5])
        self.assertEqual(sum(b.values(), []), TEXT[:13].tolist())

    def test_fitted_reversal(self):
        x = np.zeros((20, 6, 4))
        for target in (123, 321):
            m = fit(x, np.full(len(x), target), steps=6)
            self.assertEqual(CODES.ravel()[predict(m, x[:1]).argmax()], target)

    def test_rejections(self):
        for bad in (112, 127, -1):
            with self.assertRaises(ValueError):
                labels([bad])
        with self.assertRaises(ValueError):
            day_picks({"train_end": 20261130}, "2026-11-30")
        with self.assertRaises(ValueError):
            features(np.zeros((1, 5, 9)), [1], [1])


class Audit(unittest.TestCase):
    def setUp(self):
        self.r = dict(day="2026-12-10", jcd=7, rno=1, version="2.2", model="main",
                      engine="mix", engine13="mix13", wx={"wind": 4}, grade="一般",
                      state="bet", deadline="12:00", at="2026-12-10T11:50:00+09:00",
                      combos=TEXT[:13].tolist())
        self.m = dict(day="2026-12-10", jcd=7, rno=1, ref="1234abcd", verified_at="2026-12-10T02:55:00Z")
        self.detail = {"7-1": dict(self.r, tickets=[{"combo": t} for t in self.r["combos"]])}

    def test_cutoff_and_parity(self):
        self.assertEqual(len(released([self.r], [self.m], lambda _: self.detail)), 1)
        late = dict(self.m, verified_at="2026-12-10T02:55:01Z")
        with self.assertRaises(ValueError):
            released([self.r], [late], lambda _: self.detail)
        self.detail["7-1"]["tickets"].reverse()
        with self.assertRaises(ValueError):
            released([self.r], [self.m], lambda _: self.detail)

    def test_bad_receipts(self):
        for manifest in ([], [self.m, self.m]):
            with self.assertRaises(ValueError):
                released([self.r], manifest, lambda _: self.detail)
        with self.assertRaises(ValueError):
            released([dict(self.r, state="skip")], [self.m], lambda _: self.detail)

    def test_no_backfill_of_latest_non_main(self):
        late = dict(self.r, model="noex", at="2026-12-10T11:54:59+09:00")
        self.assertFalse(valid(latest([late, self.r])[7, 1], "2.2"))
        self.assertTrue(valid(self.r, "2.2"))
        for patch in [dict(wx={"wind": 5}), dict(wx={}), dict(grade="G1"),
                      dict(engine13=None), dict(combos=["1-2-3"] * 13)]:
            self.assertFalse(valid(dict(self.r, **patch), "2.2"))

    def test_known_major_excluded(self):
        # 2026-08-07 Tokuyama (venue 18) vs the same day at another venue.
        arr = dict(ordinary=np.ones(3, bool), wind=np.array([4, 4, 5]),
                   day=np.array([20260807] * 3), venue=np.array([18, 1, 1]))
        self.assertEqual(reference_pool(arr).tolist(), [False, True, False])

    def test_paired_removal_and_exact_order(self):
        base = TEXT[:13].tolist()
        alt = [TEXT[5]] + TEXT[13:25].tolist()
        keys = [("2026-12-10", 2, i) for i in range(1, 5)]
        rows = [dict(key=k, state="bet" if i != 2 else "skip", base=base, new=alt)
                for i, k in enumerate(keys)]
        final = {keys[0]: (TEXT[0], 9000), keys[1]: (TEXT[5], 700), keys[2]: (TEXT[15], 1500)}
        out = evaluate(rows, final)
        self.assertEqual(out["unsettled"], 1)
        self.assertEqual(out["bet"]["all"]["lost"], 1)
        self.assertEqual(out["bet"]["all"]["cost_each"], 2600)
        self.assertEqual(out["skip"]["all"]["gained"], 1)
        self.assertEqual(out["bet"]["removed"], [keys[0], 9000])
        for tag in ("base", "new"):
            self.assertEqual(out["bet"]["without_largest"][tag]["yen"], 700)
        with self.assertRaises(ValueError):
            evaluate(rows + rows[:1], final)


if __name__ == "__main__":
    unittest.main()
