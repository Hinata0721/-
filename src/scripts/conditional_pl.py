"""Offline top-three Plackett–Luce baseline with one shared linear utility."""

from itertools import combinations, permutations

import numpy as np
from scipy.optimize import minimize


N_BOATS = 6
PERMS = np.array(list(permutations(range(N_BOATS), 3)), dtype=np.intp)
FIRST, SECOND, THIRD = PERMS.T
BATCH_SIZE = 4096


def _features(x):
    x = np.asarray(x, dtype=np.float32, order="C")
    if x.ndim != 3 or x.shape[1] != N_BOATS or x.shape[2] == 0:
        raise ValueError("x must have shape (n_races, 6, n_features)")
    if not np.isfinite(x).all():
        raise ValueError("x must be finite; preprocess using the training period")
    return x


def _objective(coef, flat, y, l2):
    rows = np.arange(len(y))
    scores = (flat @ coef.astype(np.float32)).reshape(len(y), N_BOATS).astype(np.float64)
    # After each observed choice, remove that boat from later denominators.
    remaining_scores = scores.copy()
    residual = np.zeros_like(scores)
    loss = 0.0
    for picked in y.T:
        offset = remaining_scores.max(axis=1)
        weight = np.exp(remaining_scores - offset[:, None])
        denom = weight.sum(axis=1)
        loss += (np.log(denom) + offset - scores[rows, picked]).sum()
        residual += weight / denom[:, None]
        residual[rows, picked] -= 1.0
        remaining_scores[rows, picked] = -np.inf

    grad = flat.T @ (residual.ravel() / len(y)).astype(np.float32)
    return loss / len(y) + l2 * np.dot(coef, coef) / 2, grad.astype(np.float64) + l2 * coef


def _logsumexp(scores):
    offset = scores.max(axis=1)
    return offset + np.log(np.exp(scores - offset[:, None]).sum(axis=1))


class PlackettLuce:
    """Utilities fitted once, with no rank-specific weights or temperatures."""

    def __init__(self, coef, converged=True):
        self.coef_ = np.asarray(coef, dtype=np.float64)
        self.converged_ = converged

    def predict(self, x):
        """Return normalized probabilities in lexicographic permutation order."""
        x = _features(x)
        if x.shape[-1] != len(self.coef_):
            raise ValueError("x feature count does not match the trained model")
        p = np.empty((len(x), len(PERMS)), dtype=np.float64)
        # Compute each denominator once, including unordered exclusion pairs.
        for start in range(0, len(x), BATCH_SIZE):
            sl = slice(start, start + BATCH_SIZE)
            scores = (x[sl] @ self.coef_.astype(np.float32)).astype(np.float64)
            scores -= scores.max(axis=1, keepdims=True)
            den1 = _logsumexp(scores)
            den2 = np.empty_like(scores)
            den3 = np.zeros((len(scores), N_BOATS, N_BOATS))
            for a in range(N_BOATS):
                den2[:, a] = _logsumexp(scores[:, np.arange(N_BOATS) != a])
            for a, b in combinations(range(N_BOATS), 2):
                keep = (np.arange(N_BOATS) != a) & (np.arange(N_BOATS) != b)
                den3[:, a, b] = den3[:, b, a] = _logsumexp(scores[:, keep])
            p[sl] = np.exp(
                (scores[:, FIRST] - den1[:, None])
                + (scores[:, SECOND] - den2[:, FIRST])
                + (scores[:, THIRD] - den3[:, FIRST, SECOND])
            )
        return p


def fit(x, y, *, l2=1e-4, max_iter=120):
    """Fit from observed top threes (zero-based distinct boat indices)."""
    x = _features(x)
    y = np.asarray(y)
    if not len(x) or y.shape != (len(x), 3) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("y must be a non-empty (n_races, 3) integer array")
    if (
        (y < 0).any()
        or (y >= N_BOATS).any()
        or (np.diff(np.sort(y, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("y must contain three distinct boat indices per race")
    if not np.isfinite(l2) or l2 < 0 or max_iter < 1:
        raise ValueError("l2 must be finite and nonnegative; max_iter must be positive")
    result = minimize(
        _objective,
        np.zeros(x.shape[-1], dtype=np.float64),
        args=(x.reshape(-1, x.shape[-1]), y, l2),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=max_iter, gtol=2e-5, ftol=1e-9),
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError(f"Plackett–Luce optimization failed: {result.message}")
    return PlackettLuce(result.x, converged=bool(result.success))
