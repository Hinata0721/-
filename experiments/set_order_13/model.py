"""Set first, order second: a normalized distribution on all 20 × 6 outcomes."""
from itertools import combinations, permutations
import numpy as np
from scipy.optimize import minimize, minimize_scalar

SETS = np.array(list(combinations(range(6), 3)))
ORDER = np.array(list(permutations(range(3))))
TRIPLES = SETS[:, ORDER]
CODES = (TRIPLES + 1) @ [100, 10, 1]
INDEX = np.full(667, -1)
INDEX[CODES] = np.arange(120).reshape(20, 6)
MEMBER = np.eye(6)[SETS].sum(axis=1)
# Within a set, the first and second finishers get role utilities, third is reference.
ROLE = np.eye(3)[ORDER[:, :2]].transpose(0, 2, 1).reshape(6, 6)
TEXT = np.array(["-".join(str(v) for v in code) for code in (TRIPLES.reshape(-1, 3) + 1)])


def labels(tri):
    y = np.asarray(tri)
    if y.dtype.kind not in "iu" or y.ndim != 1 or (y < 0).any() or (y >= len(INDEX)).any():
        raise ValueError("Expected three-digit ordered results")
    z = INDEX[y]
    if (z < 0).any():
        raise ValueError("Invalid ordered result")
    return np.divmod(z, 6)


def features(card, venue, race):
    """Only printed race-card fields. Missing local/equipment history ≠ poor performance."""
    b = np.asarray(card, dtype=np.float64)
    venue, race = np.asarray(venue), np.asarray(race)
    if (b.shape != (len(b), 6, 9) or venue.shape != (len(b),) or race.shape != venue.shape
            or not np.isfinite(b).all() or not np.isin(venue, range(1, 25)).all()
            or not np.isin(race, range(1, 13)).all()):
        raise ValueError("Expected six ordered lanes, venue 1..24 and race 1..12")
    nat, n2, loc, l2, motor, hull, age, kg, grade = b.transpose(2, 0, 1)
    strength = (nat - 5) / 1.6
    two = (n2 - 33) / 20
    local_gap = np.where(loc > 0, (loc - nat) / 2, 0)
    engine = np.where(motor > 0, (motor - 33) / 15, 0)
    lane = np.broadcast_to(np.eye(6), (len(b), 6, 6))
    inside = np.column_stack((np.zeros(len(b)), strength[:, :-1]))
    outside = np.column_stack((strength[:, 1:], np.zeros(len(b))))
    base = np.stack([strength, strength ** 2, two, local_gap, (loc == 0),
                     np.where(loc > 0, (l2 - n2) / 25, 0), engine, motor == 0,
                     np.where(hull > 0, (hull - 33) / 15, 0), hull == 0,
                     (age - 40) / 12, (kg - 52) / 4, grade - 1.5, grade == 0,
                     grade == 3, inside, outside, np.maximum(inside - strength, 0),
                     np.maximum(outside - strength, 0), strength * engine], axis=-1)
    # A rival's strength effect can differ by lane; e.g., lane 2 vs a strong lane 1.
    fields = [base, lane * strength[..., None], lane * inside[..., None],
              lane * outside[..., None], lane * engine[..., None],
              lane * ((race[:, None, None] - 6.5) / 4)]
    # Fixed effects for venue × inner-lane advantage.
    fields.append(np.eye(24)[venue.astype(int) - 1, None, :] * lane[:, :, :1])
    return np.clip(np.concatenate(fields, axis=2), -4, 4)


def normalize(a):
    m = a.max(axis=-1, keepdims=True)
    z = np.exp(a - m)
    return z / z.sum(axis=-1, keepdims=True)


def component(x, truth, offset, design, groups, penalty, steps):
    """Grouped conditional logistic likelihood, shared slopes and shrunk group intercepts."""
    n, lanes, d = x.shape
    roles, options = design.shape[1] // lanes, len(design)
    X = x.reshape(-1, d)
    row = np.arange(n)
    counts = np.arange(groups * options).reshape(groups, options)[offset]

    def loss(w):
        coef = w[:d * roles].reshape(d, roles)
        intercept = w[d * roles:].reshape(groups, options)
        util = (X @ coef).reshape(n, -1)
        p = normalize(util @ design.T + intercept[offset])
        value = -np.log(p[row, truth]).mean() + penalty * (w @ w) / 2
        p[row, truth] -= 1
        du = (p @ design).reshape(n * lanes, roles)
        db = np.bincount(counts.ravel(), p.ravel(), minlength=groups * options)
        g = np.r_[(X.T @ du).ravel(), db] / n + penalty * w
        return value, g

    start = np.zeros(d * roles + groups * options)
    result = minimize(loss, start, method="L-BFGS-B", jac=True,
                      options={"maxiter": steps, "ftol": 1e-9})
    if result.status not in (0, 1) or not np.isfinite(result.fun):
        raise RuntimeError(result.message)
    return (result.x[:d * roles].reshape(d, roles),
            result.x[d * roles:].reshape(groups, options), int(result.nit))


def fit(x, tri, steps=45, penalty=0.00035):
    s, o = labels(tri)
    if not len(s) or len(s) != len(x):
        raise ValueError("Empty or mismatched training rows")
    a, b, ni = component(x, s, np.zeros_like(s), MEMBER, 1, penalty, steps)
    selected = x[np.arange(len(x))[:, None], SETS[s]]
    c, d, nj = component(selected, o, s, ROLE, 20, penalty, steps)
    return {"beta": np.column_stack((a, c)).tolist(), "set_bias": b[0].tolist(),
            "order_bias": d.tolist(), "iterations": [ni, nj], "scale": [1., 1.]}


def logits(model, x):
    util = x @ np.asarray(model["beta"])
    a = util[:, :, 0] @ MEMBER.T + model["set_bias"]
    b = (util[:, TRIPLES[:, :, 0], 1] + util[:, TRIPLES[:, :, 1], 2] + model["order_bias"])
    return a, b


def calibrate(model, x, tri):
    s, o = labels(tri)
    rows = np.arange(len(x))
    a, b = logits(model, x)
    def tune(z, y):
        def nll(scale):
            return -np.log(normalize(z * scale)[rows, y]).mean()
        return float(minimize_scalar(nll, bounds=(0.5, 1.5), method="bounded").x)
    return [tune(a, s), tune(b[rows, s], o)]


def predict(model, x):
    a, b = logits(model, x)
    m, n = model["scale"]
    return (normalize(a * m)[:, :, None] * normalize(b * n)).reshape(len(x), 120)


def top13(p):
    return np.argsort(-p, axis=1, kind="stable")[:, :13]


def bands(p):
    t = TEXT[top13(p)].tolist()
    return [{"本命": row[:3], "抑え": row[3:8], "穴": row[8:]} for row in t]
