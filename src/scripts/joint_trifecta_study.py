"""Offline miss diagnosis and joint-list 18-race comparison using PR #5's split and scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import conditional_backtest as bt
from joint_trifecta import JointTrifecta, PERMS, fit

TEMPS = (.80, .90, 1., 1.10, 1.25)
WEIGHTS = (0., .15, .30, .50, .70, 1.)
MODE = "target18_day_rank_retrospective"
THRESHOLD_MODE = "validation_cutoff"
SAME_RACES = "current_model_selected_races"


def daily18(dates, probability):
    _, conf, _ = bt.tickets(probability)
    return bt.top_by_day(dates.reset_index(drop=True), conf)


def explain_misses(p, labels, selected):
    """Partition all misses by how much of the true result any top-13 ticket covered."""
    y = labels[selected]
    if np.any(y < 0):
        raise ValueError("Diagnosis requires valid trifectas")
    ranking = np.argsort(-p[selected], axis=1, kind="stable")
    true_rank = (ranking == y[:, None]).argmax(axis=1) + 1
    top = PERMS[ranking[:, :13]]
    true = PERMS[y]
    first = np.any(top[:, :, 0] == true[:, None, 0], axis=1)
    first_second = np.any(np.all(top[:, :, :2] == true[:, None, :2], axis=2), axis=1)
    hit = true_rank <= 13
    return dict(n=len(y), hit=int(hit.sum()), first_missing=int((~first).sum()),
                first_only=int((first & ~first_second).sum()),
                first_second_only=int((first_second & ~hit).sum()),
                rank_14_20=int(((true_rank >= 14) & (true_rank <= 20)).sum()),
                rank_21_30=int(((true_rank >= 21) & (true_rank <= 30)).sum()),
                rank_31_plus=int((true_rank >= 31).sum()))


def switched_oracle(first_tickets, second_tickets, labels, selected):
    """Diagnostic only: pick either whole ticket list using hindsight, never a prediction."""
    y = labels[selected, None]
    a = np.any(first_tickets[selected] == y, axis=1)
    b = np.any(second_tickets[selected] == y, axis=1)
    return dict(n=len(y), current_only=int((a & ~b).sum()), joint_only=int((~a & b).sum()),
                both_hit=int((a & b).sum()), neither=int((~a & ~b).sum()))


def softmax(s):
    q = np.exp(s - s.max(axis=1, keepdims=True))
    return q / q.sum(axis=1, keepdims=True)


def mix(ref, joint, weight):
    if weight == 0:
        return ref
    if weight == 1:
        return joint
    z = (1 - weight) * np.log(np.clip(ref, 1e-9, 1)) + weight * np.log(np.clip(joint, 1e-9, 1))
    return softmax(z)


def preserve_first(ref, p):
    """Keep the incumbent's first-place marginal; use p for the order conditional on it."""
    base = ref.reshape(-1, 6, 20).sum(axis=2, keepdims=True)
    q = p.reshape(-1, 6, 20)
    return (base * q / q.sum(axis=2, keepdims=True)).reshape(-1, 120)


def tune(races, labels, logits, ref, days):
    """Temperature by validation NLL; blend by validation-only matched-volume stats."""
    def nll(t):
        p = softmax(logits / t)
        return float(-np.log(np.clip(p[np.arange(len(p)), labels], 1e-12, 1)).mean())
    t = min(TEMPS, key=nll)
    joint = softmax(logits / t)
    def grid(fix_first):
        stats = []
        for w in WEIGHTS:
            probs = mix(ref, joint, w)
            if fix_first and w != 0:
                probs = preserve_first(ref, probs)
            top, confidence, stakes = bt.tickets(probs)
            selected = bt.top_by_day(races.date.reset_index(drop=True), confidence)
            stats.append({"weight": w, **bt.summary(races, labels, top, stakes, selected, days)})
        # Do not select a mix that already lowers ROI on validation.
        strongest = max((s for s in stats if s["roi"] >= stats[0]["roi"]),
                        key=lambda s: (s["hit_rate"], s["roi"], -s["weight"]))
        return strongest["weight"], stats
    w, stats = grid(False)
    wf, stats_first = grid(True)
    return t, w, stats, wf, stats_first


def pool(results, names):
    out = {}
    for name in names:
        out[name] = {}
        for mode in (MODE, THRESHOLD_MODE, SAME_RACES):
            rows = [f["models"][name][mode] for f in results.values()]
            out[name][mode] = bt.pack(*(sum(m[k] for m in rows)
                                        for k in ("n", "hits", "spent", "payout", "days")))
    return out


def prepare(races, labels, manifest, root, fold):
    v, t, end = map(pd.Timestamp, bt.FOLDS[fold])
    eligible = races.date.between(v, end).to_numpy() & races.wind.between(0, 4).to_numpy()
    scored = np.flatnonzero(eligible & (labels >= 0) & races.tri_pay.gt(0).to_numpy())
    ref, match = bt.load_reference(races.iloc[scored], root / fold, manifest[fold])
    scored = scored[match]
    dates = races.iloc[scored].reset_index(drop=True)
    return scored, dates, ref[match], v, t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--reference-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=Path(__file__).with_name("conditional_reference.json"))
    ap.add_argument("--output", type=Path, required=True, help="a new output directory")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--fold", choices=bt.FOLDS, action="append")
    ap.add_argument("--diagnose-only", action="store_true")
    ap.add_argument("--reuse-trained", type=Path, help="reuse this experiment's fitted weights for evaluation")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "summary.json"
    manifest = json.loads(args.manifest.read_text())
    folds = args.fold or list(bt.FOLDS)
    races, raw, racer, _, labels, cols = bt.load_features(args.features)
    report = dict(folds={}, features=cols, epochs=args.epochs, seed=20261206)
    names = ("current_mix", "joint_nn", "validation_blend", "keep_first_blend")
    prior = json.loads((args.reuse_trained / "summary.json").read_text()) if args.reuse_trained else None
    if prior and (prior["epochs"] != args.epochs or prior["features"] != cols or prior["seed"] != 20261206):
        raise ValueError("Weights must match this experiment's seed, epochs and feature list")
    for fold in folds:
        ix, dates, ref, v, t = prepare(races, labels, manifest, args.reference_dir, fold)
        valid = (dates.date < t).to_numpy()
        holdout = np.flatnonzero(~valid)
        target = labels[ix]
        entry = {
            "test_start": bt.FOLDS[fold][1], "test_end": bt.FOLDS[fold][2],
            "test_candidates": len(holdout),
            "validation_misses": explain_misses(ref, target, np.flatnonzero(valid)[daily18(dates.date[valid], ref[valid])]),
            "test_misses": explain_misses(ref, target, holdout[daily18(dates.date.iloc[holdout], ref[holdout])]),
        }
        print(f"{fold} baseline: {entry['test_misses']}", flush=True)
        report["folds"][fold] = entry
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        if args.diagnose_only:
            continue
        train = np.flatnonzero((races.date < v).to_numpy() & (labels >= 0))
        valid_model = np.flatnonzero(races.date.between(v, t, inclusive="left").to_numpy() & (labels >= 0))
        x, mean, std = bt.preprocess(raw, train, cols)
        ids, roster = bt.racer_ids(racer, train)
        if prior is None:
            model, training = fit(x, ids, labels, train, valid_model, epochs=args.epochs)
        else:
            prepared = args.reuse_trained / f"joint_preprocessing_{fold}.npz"
            with np.load(prepared, allow_pickle=False) as saved:
                for key, current in (("mean", mean), ("std", std), ("roster", roster)):
                    if not np.array_equal(saved[key], current):
                        raise ValueError(f"{fold}: stored {key} does not match the input")
            model = JointTrifecta(x.shape[-1], int(ids[train].max()))
            model.load_state_dict(torch.load(args.reuse_trained / f"joint_{fold}.pt", weights_only=True))
            training = {k: prior["folds"][fold]["training"][k] for k in ("epoch", "validation_nll")}
        s = model.logits(x[ix], ids[ix])
        t_hat, w_hat, stats, w_first, stats_first = tune(
            dates.loc[valid].reset_index(drop=True), target[valid], s[valid], ref[valid], (t-v).days)
        p = softmax(s / t_hat)
        entry["training"] = {**training, "temperature": t_hat, "weight": w_hat,
                             "validation_blend_grid": stats, "keep_first_weight": w_first,
                             "keep_first_validation_grid": stats_first}
        entry["models"] = {}
        selected_ref = holdout[daily18(dates.date.iloc[holdout], ref[holdout])]
        days_test = (pd.Timestamp(bt.FOLDS[fold][-1]) - t).days + 1
        fixed = preserve_first(ref, mix(ref, p, w_first)) if w_first else ref
        predictions = (ref, p, mix(ref, p, w_hat), fixed)
        entry["switched_oracle"] = switched_oracle(bt.tickets(ref)[0], bt.tickets(p)[0], target, selected_ref)
        for name, prob in zip(names, predictions):
            top, _, stakes = bt.tickets(prob)
            entry["models"][name] = bt.evaluate(dates, target, prob, fold)
            entry["models"][name][SAME_RACES] = bt.summary(
                dates, target, top, stakes, selected_ref, days_test)
        torch.save(model.state_dict(), args.output / f"joint_{fold}.pt")
        np.savez_compressed(args.output / f"joint_preprocessing_{fold}.npz",
                            feature_names=cols, mean=mean, std=std, roster=roster)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"{fold}: completed; blend weight {w_hat:.2f}", flush=True)
    for split in ("validation_misses", "test_misses"):
        rows = [f[split] for f in report["folds"].values()]
        report[split] = {k: sum(r[k] for r in rows) for k in rows[0]}
    if not args.diagnose_only:
        oracle = [f["switched_oracle"] for f in report["folds"].values()]
        report["switched_oracle"] = {k: sum(f[k] for f in oracle) for k in oracle[0]}
        report["pooled"] = pool(report["folds"], names)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
