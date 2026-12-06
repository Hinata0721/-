"""Offline three-way stacking study using the incumbent and both experimental models."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch

import conditional_backtest as bt
from conditional_nn import ConditionalTrifecta
from joint_trifecta import JointTrifecta
from joint_trifecta_study import MODE, SAME_RACES, THRESHOLD_MODE, daily18, pool, prepare, softmax

WEIGHTS = (0.1, 0.2, 0.35, 0.5, 0.7, 1.)
SPLITS = (0.25, 0.5, 0.75)


def mix_two_new_then_current(p, new_weight, conditional_fraction):
    """First mix both challengers, then add that mixture to the incumbent."""
    if not new_weight:
        return p[:, 0]
    new = conditional_fraction * p[:, 1] + (1 - conditional_fraction) * p[:, 2]
    return (1 - new_weight) * p[:, 0] + new_weight * new


def gate_inputs(p):
    """Unlabeled race-by-race model confidence and disagreement."""
    top = np.partition(p, -13, axis=2)[:, :, -13:].sum(axis=2)
    first = p.reshape(-1, 3, 6, 20).sum(axis=3).max(axis=2)
    differences = [.5 * np.abs(p[:, i] - p[:, j]).sum(axis=1) for i, j in ((0, 1), (0, 2), (1, 2))]
    return np.column_stack((top, first, *differences)).astype(np.float64)


def fit_gate(p, labels):
    h = gate_inputs(p)
    mean, scale = h.mean(axis=0), np.maximum(h.std(axis=0), 1e-6)
    x = np.column_stack((np.ones(len(p)), np.clip((h - mean) / scale, -6, 6)))
    correct = p[np.arange(len(p)), :, labels].astype(np.float64)
    prior = np.array([.70, .15, .15])
    log_prior = np.log(prior)
    def loss(flat):
        beta = flat.reshape(x.shape[1], 3)
        w = softmax(x @ beta + log_prior)
        m = np.maximum((w * correct).sum(axis=1), 1e-12)
        posterior = w * correct / m[:, None]
        value = -np.log(m).mean() + .025 * np.sum(beta**2)
        gradient = x.T @ (w - posterior) / len(x) + .05 * beta
        return value, gradient.ravel()
    result = minimize(loss, np.zeros(x.shape[1] * 3), jac=True, method="L-BFGS-B")
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"stacking optimizer failed: {result.message}")
    return mean, scale, result.x.reshape(x.shape[1], 3), log_prior


def gate_predict(p, state, contribution):
    if not contribution:
        return p[:, 0]
    mean, scale, beta, log_prior = state
    h = np.clip((gate_inputs(p) - mean) / scale, -6, 6)
    weights = softmax(np.column_stack((np.ones(len(p)), h)) @ beta + log_prior)
    model = np.einsum("nm,nmk->nk", weights, p)
    return (1-contribution) * p[:, 0] + contribution * model


def calibrate(p, races, labels, start, end, gate):
    """Tune only on the latter validation block, never on the test block."""
    days = (end - start).days
    if days < 1:
        raise ValueError("empty calibration period")
    def measure(q):
        top, conf, stakes = bt.tickets(q)
        selected = bt.top_by_day(races.date.reset_index(drop=True), conf)
        return bt.summary(races, labels, top, stakes, selected, days)
    baseline = measure(p[:, 0])
    static = [dict(new_weight=0., conditional_fraction=.5, **baseline)]
    for a in WEIGHTS:
        for b in SPLITS:
            static.append(dict(new_weight=a, conditional_fraction=b, **measure(mix_two_new_then_current(p, a, b))))
    adaptive = [dict(contribution=0., **baseline)]
    for w in WEIGHTS:
        adaptive.append(dict(contribution=w, **measure(gate_predict(p, gate, w))))
    def choose(rows, wkey):
        eligible = [s for s in rows if s["roi"] >= baseline["roi"]]
        return max(eligible, key=lambda s: (s["hit_rate"], s["roi"], -s[wkey]))
    return choose(static, "new_weight"), choose(adaptive, "contribution"), static, adaptive


def component_predictions(x, ids, train, mean, std, roster, ix, fold, seq, joint):
    for path in (seq / f"model_{fold}.npz", joint / f"joint_preprocessing_{fold}.npz"):
        with np.load(path, allow_pickle=False) as record:
            for name, data in (("mean", mean), ("std", std), ("roster", roster)):
                if not np.array_equal(record[name], data):
                    raise ValueError(f"{path.name}: {name} does not match the input")
    model = ConditionalTrifecta(x.shape[-1], int(ids[train].max()))
    model.load_state_dict(torch.load(seq / f"conditional_nn_{fold}.pt", weights_only=True))
    conditional = model.predict(x[ix], ids[ix])
    model = JointTrifecta(x.shape[-1], int(ids[train].max()))
    model.load_state_dict(torch.load(joint / f"joint_{fold}.pt", weights_only=True))
    config = json.loads((joint / "summary.json").read_text())
    temp = config["folds"][fold]["training"]["temperature"]
    direct = softmax(model.logits(x[ix], ids[ix]) / temp)
    return conditional, direct


def measure(races, labels, p, fold, ref_selected):
    test_from, test_to = map(pd.Timestamp, bt.FOLDS[fold][1:])
    top, _, stakes = bt.tickets(p)
    result = bt.evaluate(races, labels, p, fold)
    result[SAME_RACES] = bt.summary(races, labels, top, stakes, ref_selected, (test_to-test_from).days+1)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--reference-dir", type=Path, required=True)
    ap.add_argument("--sequential-dir", type=Path, required=True)
    ap.add_argument("--joint-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--manifest", type=Path, default=Path(__file__).with_name("conditional_reference.json"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    manifest = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "summary.json"
    races, raw, racers, _, labels, cols = bt.load_features(args.features)
    report = dict(folds={}, features=cols)
    names = ("current_mix", "equal_new25", "validation_static", "adaptive_gate")
    for fold in bt.FOLDS:
        ix, dates, ref, v, t = prepare(races, labels, manifest, args.reference_dir, fold)
        train = np.flatnonzero((races.date < v).to_numpy() & (labels >= 0))
        print(f"{fold}: predicting component models for {len(ix)} races", flush=True)
        x, mean, std = bt.preprocess(raw, train, cols)
        ids, roster = bt.racer_ids(racers, train)
        seq, direct = component_predictions(x, ids, train, mean, std, roster, ix, fold,
                                            args.sequential_dir, args.joint_dir)
        p = np.stack((ref, seq, direct), axis=1)
        target = labels[ix]
        split = v + pd.Timedelta(days=int(.6*(t-v).days))
        train_gate = (dates.date < split).to_numpy()
        cal = dates.date.between(split, t, inclusive="left").to_numpy()
        if not train_gate.any() or not cal.any():
            raise ValueError(f"{fold}: not enough early and late validation examples")
        gate = fit_gate(p[train_gate], target[train_gate])
        static, adaptive, sg, ag = calibrate(p[cal], dates.loc[cal].reset_index(drop=True), target[cal],
                                              split, t, gate)
        holdout = np.flatnonzero((dates.date >= t).to_numpy())
        ref_selected = holdout[daily18(dates.date.iloc[holdout], ref[holdout])]
        predictions = (ref, mix_two_new_then_current(p, .25, .5),
                       mix_two_new_then_current(p, static["new_weight"], static["conditional_fraction"]),
                       gate_predict(p, gate, adaptive["contribution"]))
        hits = np.stack([np.any(bt.tickets(p[:, j])[0][ref_selected] == target[ref_selected,None], axis=1)
                         for j in range(3)], axis=1)
        oracle_count = int(hits.any(axis=1).sum())
        entry = {
            "calibration_start": str(split.date()), "gate_train_n": int(train_gate.sum()),
            "calibration_n": int(cal.sum()), "static": static, "adaptive": adaptive,
            "static_grid": sg, "adaptive_grid": ag,
            "fixed_list_oracle": {"n": len(hits), "hits": oracle_count,
                                  "incumbent_hits": int(hits[:,0].sum())},
            "models": {n: measure(dates, target, q, fold, ref_selected) for n,q in zip(names, predictions)}
        }
        report["folds"][fold] = entry
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"{fold}: fixed mixture {static['new_weight']} / {static['conditional_fraction']}; adaptive {adaptive['contribution']}", flush=True)
    report["pooled"] = pool(report["folds"], names)
    o = [f["fixed_list_oracle"] for f in report["folds"].values()]
    report["fixed_list_oracle"] = {k: sum(row[k] for row in o) for k in o[0]}
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
