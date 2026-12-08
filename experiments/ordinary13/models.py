"""Rank all 120 ordered trifectas. Fitting takes cards and pre-close prices only."""
import itertools

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from common import COMBOS, INDEX

ORDER = np.array([tuple(int(x) - 1 for x in c.split("-")) for c in COMBOS])
PREFIX = [list(itertools.permutations(range(6), depth)) for depth in range(3)]
GROUPS = [np.array([[i for i in range(6) if i not in p] for p in ps]) for ps in PREFIX]


def design(card, stage):
    # National/local record, motor and boat figures are from the saved program.
    raw = np.array([card[lane] for lane in range(1, 7)])
    values = (raw - raw.mean(axis=0)) / [2, 20, 2, 20, 20, 20]
    base = np.column_stack((np.eye(6), values))
    rows = []
    for prefix, allowed in zip(PREFIX[stage], GROUPS[stage]):
        columns = [base[allowed]]
        for prior in prefix:
            distance = allowed - prior
            columns.append(np.column_stack((distance < 0, np.abs(distance) == 1,
                                            (prior == 0) * (allowed + 1) / 6)))
        rows.append(np.column_stack(columns))
    return np.array(rows)


def transitions(targets, stage):
    # Target joint mass, before normalizing over the remaining boats.
    out = []
    for prefix, allowed in zip(PREFIX[stage], GROUPS[stage]):
        mask = (ORDER[:, :stage] == prefix).all(axis=1)
        out.append([targets[:, mask & (ORDER[:, stage] == i)].sum(axis=1) for i in allowed])
    return np.asarray(out).transpose(2, 0, 1)


def fit(train):
    targets = np.array([market for _, _, market in train])
    weights = []
    for stage in range(3):
        x = np.array([design(card, stage) for _, card, _ in train])
        y = transitions(targets, stage)
        mass = y.sum(axis=2, keepdims=True)
        def objective(w):
            scores = x @ w
            logp = scores - logsumexp(scores, axis=2, keepdims=True)
            loss = -(y * logp).sum() / len(x) + .005 * (w @ w)
            residual = mass * np.exp(logp) - y
            grad = np.einsum("rgkf,rgk->f", x, residual) / len(x) + .01 * w
            return loss, grad
        result = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B",
                          options={"ftol": 1e-12, "gtol": 1e-8})
        if not result.success:
            raise RuntimeError(result.message)
        weights.append(result.x)
    return weights


def conditional(card, weights):
    p = np.ones(len(COMBOS))
    for stage, w in enumerate(weights):
        scores = design(card, stage) @ w
        transition = np.exp(scores - logsumexp(scores, axis=1, keepdims=True))
        for idx, (prefix, allowed) in enumerate(zip(PREFIX[stage], GROUPS[stage])):
            mask = (ORDER[:, :stage] == prefix).all(axis=1)
            p[mask] *= transition[idx, np.searchsorted(allowed, ORDER[mask, stage])]
    if not np.isclose(p.sum(), 1):
        raise ValueError("Invalid joint distribution")
    return p


def ranked(r, alternative, weight):
    if alternative is None:
        return r["combos"]  # missing market: preserve the observed 13
    sh = r["shadow"]
    known = np.array(sh["probs18"])
    # Only top 18 production probabilities were saved. Uniform residual has
    # no preference among the remaining 102 until the challenger supplies one.
    residual = (1 - known.sum()) / (len(COMBOS) - len(known))
    if not 0 <= residual <= min(known):
        raise ValueError("Invalid top-18 mass")
    base = np.full(len(COMBOS), residual)
    indices = [INDEX[c] for c in sh["combos18"]]
    base[indices] = known
    # Preserve the site's ordering on ties. The unlogged tail is lexicographic.
    tie_order = indices + [i for i in range(len(COMBOS)) if i not in indices]
    scores = (1 - weight) * base + weight * alternative
    ordered = sorted(tie_order, key=lambda i: -scores[i])[:13]
    return [COMBOS[i] for i in ordered]
