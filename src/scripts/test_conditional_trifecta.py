import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from conditional_backtest import add_exhibition, evaluate, pack, preprocess, summary, tickets, top_by_day
from conditional_nn import ConditionalTrifecta, PERMS
from conditional_pl import PlackettLuce, fit


class ProbabilityTests(unittest.TestCase):
    def test_pl_probabilities(self):
        score = np.arange(6, dtype=np.float32)
        w = np.exp(score.astype(float))
        expected = np.array([w[a] / w.sum() * w[b] / (w.sum()-w[a])
                             * w[c] / (w.sum()-w[a]-w[b]) for a, b, c in PERMS])
        actual = PlackettLuce([1]).predict(score[None, :, None])[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-12)
        self.assertAlmostEqual(actual.sum(), 1.0)

    def test_pl_rejects_duplicate_labels(self):
        with self.assertRaises(ValueError):
            fit(np.zeros((1, 6, 2)), [[0, 1, 1]])

    def test_nn_mask_and_probabilities(self):
        torch.manual_seed(42)
        net = ConditionalTrifecta(2, 1).eval()
        x = np.arange(24, dtype=np.float32).reshape(2, 6, 2) / 10
        ids = np.zeros((2, 6), dtype=np.int64)
        p = net.predict(x, ids, chunk=1)
        h = net.encode_race(torch.from_numpy(x), torch.from_numpy(ids))
        prefix_a, prefix_b = torch.tensor([[0], [2]]), torch.tensor([[2], [5]])
        logits = net.logits(h, prefix_a, prefix_b)
        for n in range(2):
            self.assertEqual(int(logits[n].isneginf().sum()), 2)
            self.assertTrue(logits[n, 0, prefix_a[n, 0]].isneginf())
            self.assertTrue(logits[n, 0, prefix_b[n, 0]].isneginf())
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=2e-7)
        for n, path in enumerate(((0, 2, 3), (2, 5, 4))):
            k = np.flatnonzero((PERMS == path).all(1))[0]
            np.testing.assert_allclose(p[n, k], np.exp(-float(net.loss(
                torch.from_numpy(x[n:n+1]), torch.from_numpy(ids[n:n+1]),
                torch.tensor([path])).detach())), rtol=2e-6)

    def test_preprocessing_does_not_look_at_holdout(self):
        x = np.array([[[1.], [3.]], [[999.], [np.nan]]], dtype=np.float32)
        z, mean, std = preprocess(x, np.array([0]), ["feature"])
        np.testing.assert_equal(mean, [2.])
        np.testing.assert_equal(std, [1.])
        np.testing.assert_equal(z[:, :, 0], [[-1., 1.], [8., 0.]])


class BacktestTests(unittest.TestCase):
    def test_daily_cap_is_stable(self):
        dates = pd.Series(pd.to_datetime(["2025-01-01"]*20 + ["2025-01-02"]*2))
        ix = top_by_day(dates, np.ones(len(dates)))
        np.testing.assert_equal(ix, list(range(18)) + [20, 21])

    def test_stake_and_payout(self):
        p = np.full((2, 120), 1 / 120)
        top, _, stake = tickets(p)
        self.assertTrue((stake == 300).all())
        np.testing.assert_equal(top[0], np.arange(13))
        s = summary(pd.DataFrame({"tri_pay": [680, 900]}), np.array([0, 99]),
                    top, stake, np.arange(2), 1)
        self.assertEqual(s, pack(2, 1, 7800, 2040, 1))

    def test_evaluation_never_fits_cutoff_on_test(self):
        races = pd.DataFrame({"date": pd.to_datetime(["2024-12-31", "2025-01-01"]), "tri_pay": [500, 500]})
        p = np.full((2, 120), 1 / 120)
        first = evaluate(races, np.array([0, 0]), p, "A")
        p[1] = 0
        p[1, 0] = 1
        second = evaluate(races, np.array([0, 0]), p, "A")
        self.assertEqual(first["validation_threshold"], second["validation_threshold"])

    def test_exhibition_join_preserves_unmatched(self):
        frame = pd.DataFrame({"date": pd.to_datetime(["2025-01-01"]*2),
                              "jcd": [1, 1], "rno": [1, 1], "lane": [1, 2],
                              "deadline": ["10:00", "10:00"]})
        extra = frame.iloc[:1].drop(columns="deadline").assign(
            ex_entry_course=2, ex_start_time=.14, captured_at="2025-01-01T09:45:00+09:00")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ex.parquet"
            extra.to_parquet(path)
            result = add_exhibition(frame, path)
            self.assertEqual(result.loc[0, "ex_entry_course"], 2)
            self.assertTrue(np.isnan(result.loc[1, "ex_start_time"]))
            extra.assign(captured_at="2025-01-01T10:00:00+09:00").to_parquet(path)
            with self.assertRaisesRegex(ValueError, "deadline"):
                add_exhibition(frame, path)
            pd.concat([extra, extra]).to_parquet(path)
            with self.assertRaises(pd.errors.MergeError):
                add_exhibition(frame, path)


if __name__ == "__main__":
    unittest.main()
