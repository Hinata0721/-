"""Experimental autoregressive conditional network (no live dependencies)."""

from copy import deepcopy
from itertools import permutations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PERMS = np.array(list(permutations(range(6), 3)))
PAIRS = PERMS[::4, :2].copy()


class ConditionalTrifecta(nn.Module):
    def __init__(self, features, racers, width=48):
        super().__init__()
        self.racers = nn.Embedding(racers + 1, 8, padding_idx=0)
        self.encode = nn.Sequential(
            nn.Linear(features + 8, width), nn.SiLU(), nn.LayerNorm(width)
        )
        self.field = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU())
        self.first = nn.Linear(width, 1)
        self.second = self._head(width * 2, width)
        self.third = self._head(width * 3, width)

    @staticmethod
    def _head(n_in, width):
        return nn.Sequential(nn.Linear(n_in, width), nn.SiLU(), nn.Linear(width, 1))

    def encode_race(self, x, ids):
        h = self.encode(torch.cat((x, self.racers(ids)), dim=-1))
        return self.field(torch.cat((h, h.mean(dim=1, keepdim=True).expand_as(h)), dim=-1))

    def logits(self, h, first=None, second=None):
        """Score remaining boats for B x P prefixes, in lane order."""
        if first is None:
            return self.first(h).squeeze(-1)
        batch = torch.arange(len(h), device=h.device)[:, None]
        candidates = h[:, None, :, :].expand(-1, first.shape[1], -1, -1)
        winner = h[batch, first][:, :, None, :].expand_as(candidates)
        lanes = torch.arange(6, device=h.device)
        mask = lanes == first[..., None]
        if second is None:
            score = self.second(torch.cat((candidates, winner), dim=-1))
        else:
            runner = h[batch, second][:, :, None, :].expand_as(candidates)
            mask = mask | (lanes == second[..., None])
            score = self.third(torch.cat((candidates, winner, runner), dim=-1))
        return score.squeeze(-1).masked_fill(mask, -torch.inf)

    def loss(self, x, ids, y):
        h = self.encode_race(x, ids)
        a, b, c = y.T
        return (F.cross_entropy(self.logits(h), a)
                + F.cross_entropy(self.logits(h, a[:, None])[:, 0], b)
                + F.cross_entropy(self.logits(h, a[:, None], b[:, None])[:, 0], c))

    @torch.inference_mode()
    def predict(self, x, ids, chunk=256):
        self.eval()
        out = np.empty((len(x), len(PERMS)), dtype=np.float32)
        if not len(x):
            return out
        a, b, c = torch.from_numpy(PERMS.T.copy())
        pairs = torch.from_numpy(PAIRS)
        for start in range(0, len(x), chunk):
            sl = slice(start, start + chunk)
            h = self.encode_race(torch.as_tensor(x[sl]), torch.as_tensor(ids[sl]))
            p1 = self.logits(h).softmax(dim=-1)
            first = torch.arange(6).expand(len(h), -1)
            p2 = self.logits(h, first).softmax(dim=-1)
            p3 = self.logits(h, pairs[:, 0].expand(len(h), -1),
                             pairs[:, 1].expand(len(h), -1)).softmax(dim=-1)
            out[sl] = (p1[:, a] * p2[:, a, b] * p3[:, torch.arange(30).repeat_interleave(4), c]).numpy()
        return out


def fit(x, ids, y, train, valid, *, seed=20261206, epochs=22, batch=1024):
    """Teacher forcing on training dates; choose epoch on validation NLL only."""
    torch.manual_seed(seed)
    xs, ts, ys = map(torch.from_numpy, (x, ids, y))
    model = ConditionalTrifecta(x.shape[-1], int(ids[train].max()))
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.005)
    rng = np.random.default_rng(seed)
    best_loss, best_epoch, best_state = np.inf, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for ix in np.array_split(rng.permutation(train), (len(train) + batch - 1) // batch):
            opt.zero_grad(set_to_none=True)
            loss = model.loss(xs[ix], ts[ix], ys[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            opt.step()
        model.eval()
        with torch.inference_mode():
            score = sum(float(model.loss(xs[ix], ts[ix], ys[ix])) * len(ix)
                        for ix in np.array_split(valid, (len(valid) + batch - 1) // batch)) / len(valid)
        print(f"conditional epoch {epoch:2d}, validation NLL {score:.5f}", flush=True)
        if score < best_loss - 1e-4:
            best_loss, best_epoch, best_state = score, epoch, deepcopy(model.state_dict())
        elif epoch - best_epoch >= 4:
            break
    if best_state is None:
        raise ValueError("No finite validation loss")
    model.load_state_dict(best_state)
    return model.eval(), {"epoch": best_epoch, "validation_nll": best_loss}
