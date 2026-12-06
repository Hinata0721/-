"""Learn a joint score over the 120 ordered trifectas, not three conditional probabilities."""
from copy import deepcopy
from itertools import permutations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PERMS = np.array(list(permutations(range(6), 3)), dtype=np.int64)


class JointTrifecta(nn.Module):
    def __init__(self, features, racers, width=64, rank=12):
        super().__init__()
        self.register_buffer("paths", torch.from_numpy(PERMS.T.copy()))
        self.emb = nn.Embedding(racers + 1, 8, padding_idx=0)
        self.encode = nn.Sequential(nn.Linear(features + 8, width), nn.SiLU(), nn.LayerNorm(width))
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.refine = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU())
        self.role_scores = nn.Linear(width, 3)
        # 6 vectors for 3 pair interactions, 3 more for the joint three-boat interaction.
        self.factors = nn.Linear(width, 9 * rank)
        self.strength = nn.Linear(width, 4)
        self.rank = rank

    def forward(self, x, ids):
        h = self.encode(torch.cat((x, self.emb(ids)), dim=-1))
        context, _ = self.attention(h, h, h, need_weights=False)
        h = self.refine(h + context)
        a, b, c = self.paths
        scores = self.role_scores(h)
        base = scores[:, a, 0] + scores[:, b, 1] + scores[:, c, 2]
        v = self.factors(h).reshape(-1, 6, 9, self.rank).tanh()
        s = self.strength(h.mean(dim=1)).sigmoid() * 2
        ab = (v[:, a, 0] * v[:, b, 1]).sum(dim=-1)
        ac = (v[:, a, 2] * v[:, c, 3]).sum(dim=-1)
        bc = (v[:, b, 4] * v[:, c, 5]).sum(dim=-1)
        abc = (v[:, a, 6] * v[:, b, 7] * v[:, c, 8]).sum(dim=-1)
        return base + ab * s[:, :1] + ac * s[:, 1:2] + bc * s[:, 2:3] + abc * s[:, 3:]

    @torch.inference_mode()
    def logits(self, x, ids, chunk=512):
        self.eval()
        return np.concatenate([
            self(torch.from_numpy(x[start:start+chunk]), torch.from_numpy(ids[start:start+chunk])).numpy()
            for start in range(0, len(x), chunk)
        ])


def joint_loss(logits, labels):
    """Full-list likelihood plus a smooth penalty around the 13-ticket cutoff."""
    gold = logits.gather(1, labels[:, None])
    other = logits.scatter(1, labels[:, None], float("-inf"))
    boundary = other.topk(13, dim=1).values[:, -1:]
    return F.cross_entropy(logits, labels) + .20 * F.softplus((boundary - gold) / .5).mean()


def fit(x, ids, labels, train, valid, *, epochs=16, batch=768, seed=20261206):
    if not len(train) or not len(valid) or epochs < 1 or batch < 1:
        raise ValueError("Non-empty chronological splits and positive epochs and batch are required")
    torch.manual_seed(seed)
    model = JointTrifecta(x.shape[-1], int(ids[train].max()))
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=.00025)
    xs, ts, ys = (torch.from_numpy(z) for z in (x, ids, labels.astype(np.int64)))
    rng = np.random.default_rng(seed)
    best, best_epoch, state = np.inf, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = rng.permutation(train)
        for start in range(0, len(shuffled), batch):
            ix = shuffled[start:start+batch]
            opt.zero_grad(set_to_none=True)
            loss = joint_loss(model(xs[ix], ts[ix]), ys[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            opt.step()
        sched.step()
        model.eval()
        with torch.inference_mode():
            val = 0.
            for start in range(0, len(valid), batch):
                ix = valid[start:start+batch]
                val += float(F.cross_entropy(model(xs[ix], ts[ix]), ys[ix], reduction="sum"))
            val /= len(valid)
        print(f"joint epoch {epoch:2d}: validation NLL {val:.5f}", flush=True)
        if val < best - 1e-4:
            best, best_epoch, state = val, epoch, deepcopy(model.state_dict())
        elif epoch - best_epoch >= 4:
            break
    if state is None:
        raise ValueError("No finite validation loss")
    model.load_state_dict(state)
    return model.eval(), {"epoch": best_epoch, "validation_nll": best}
