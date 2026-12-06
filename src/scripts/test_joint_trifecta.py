import unittest

import numpy as np
import torch

from joint_trifecta import JointTrifecta, PERMS, joint_loss
from joint_trifecta_study import explain_misses, mix, preserve_first, softmax, switched_oracle


class JointTests(unittest.TestCase):
    def test_logits_relabel_with_the_boats(self):
        torch.manual_seed(1)
        net = JointTrifecta(3, 2).eval()
        x = torch.randn(2, 6, 3)
        ids = torch.tensor([[0, 1, 2, 0, 1, 2], [2, 0, 1, 0, 1, 2]])
        change = np.array([4, 2, 0, 1, 3, 5])
        lookup = {tuple(row): n for n, row in enumerate(PERMS)}
        mapping = [lookup[tuple(row)] for row in change[PERMS]]
        np.testing.assert_allclose(net(x[:, change], ids[:, change]).detach().numpy(),
                                   net(x, ids).detach().numpy()[:, mapping], atol=1e-6)

    def test_rank_loss_rewards_raising_the_correct_ticket(self):
        p = torch.zeros(3, 120, requires_grad=True)
        labels = torch.tensor([0, 7, 115])
        low = joint_loss(p, labels)
        low.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertTrue((p.grad[torch.arange(3), labels] < 0).all())
        q = p.detach().scatter(1, labels[:, None], 1)
        self.assertLess(joint_loss(q, labels).item(), low.item())

    def test_blend_endpoints_and_normalization(self):
        a = softmax(np.arange(120)[None, :] / 20)
        b = a[:, ::-1]
        np.testing.assert_allclose(mix(a, b, 0), a)
        np.testing.assert_allclose(mix(a, b, 1), b)
        np.testing.assert_allclose(mix(a, b, .5), np.full_like(a, 1/120))

    def test_preserving_first_changes_only_the_rest(self):
        ref = softmax(np.arange(120)[None, :] / 60)
        q = softmax(-np.arange(120)[None, :] / 60)
        out = preserve_first(ref, q).reshape(1, 6, 20)
        np.testing.assert_allclose(out.sum(2), ref.reshape(1, 6, 20).sum(2))
        np.testing.assert_allclose(out / out.sum(2, keepdims=True),
                                   q.reshape(1, 6, 20) / q.reshape(1, 6, 20).sum(2, keepdims=True))

    def test_oracle_does_not_double_count_the_hit(self):
        a = np.array([[0],[2],[0],[1]])
        b = np.array([[0],[1],[2],[2]])
        self.assertEqual(switched_oracle(a, b, np.array([0,1,0,0]), np.arange(4)),
                         dict(n=4, current_only=1, joint_only=1, both_hit=1, neither=1))

    def test_misses_partition_and_ranks(self):
        p = np.tile(np.arange(120, 0, -1), (4, 1))
        # Top 13 all start with 0; three second places represented.
        r = explain_misses(p, np.array([0, 20, 16, 13]), np.arange(4))
        self.assertEqual((r["hit"], r["first_missing"], r["first_only"], r["first_second_only"]),
                         (1, 1, 1, 1))
        self.assertEqual((r["rank_14_20"], r["rank_21_30"], r["rank_31_plus"]), (2, 1, 0))


if __name__ == "__main__":
    unittest.main()
