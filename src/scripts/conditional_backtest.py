"""Offline, chronological 13-ticket comparison. Never calls the live predictor."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import big_model2 as existing
import features
from conditional_nn import PERMS
from conditional_nn import fit as fit_nn
from conditional_pl import fit as fit_pl

KEY = ["date", "jcd", "rno"]
FOLDS = {
    "A": ("2024-07-01", "2025-01-01", "2025-06-30"),
    "B": ("2025-01-01", "2025-07-01", "2025-12-31"),
    "main": ("2025-07-01", "2026-01-01", "2026-10-18"),
}
START = "2022-01-01"
EXTRA = ["ex_entry_course", "ex_start_time"]
FEATURES = [*features.FEATS_V3, *existing.RATE, *existing.FLAGS]
COMBOS = np.array(["-".join(map(str, p + 1)) for p in PERMS])


def add_exhibition(frame, path):
    """Optional pre-race, already collected features, joined on date/venue/race/lane."""
    cols = KEY + ["lane"]
    extra = pd.read_parquet(path, columns=cols + EXTRA + ["captured_at"])
    extra["date"] = pd.to_datetime(extra["date"], errors="raise")
    for col, lo, hi in (("ex_entry_course", 1, 6), ("ex_start_time", -1, 1)):
        extra[col] = pd.to_numeric(extra[col], errors="raise")
        if not extra[col].dropna().between(lo, hi).all():
            raise ValueError(f"Invalid exhibition feature: {col}")
    if not extra["ex_entry_course"].dropna().mod(1).eq(0).all():
        raise ValueError("Exhibition course must be an integer")
    if extra[cols].isna().any().any():
        raise ValueError("Missing exhibition key")
    captured = extra["captured_at"].astype("string")
    if not captured.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False).all():
        raise ValueError("Exhibition captured_at must have a timezone")
    extra["captured_at"] = pd.to_datetime(captured, format="ISO8601", utc=True, errors="raise")
    matched = frame.merge(extra, on=cols, how="left", validate="one_to_one")
    deadline = (matched.date + pd.to_timedelta(matched.deadline.astype("string") + ":00", errors="coerce"))
    deadline = deadline.dt.tz_localize("Asia/Tokyo").dt.tz_convert("UTC")
    if (matched.captured_at.notna() & (deadline.isna() | matched.captured_at.ge(deadline))).any():
        raise ValueError("Exhibition must be captured before the race deadline")
    return matched.drop(columns="captured_at")


def load_features(path, exhibition=None, *, end=FOLDS["main"][-1]):
    full = pd.read_parquet(path)
    full["date"] = pd.to_datetime(full["date"], errors="raise")
    full = full.loc[full.date.between(START, end)]
    print("Calculating existing ratings", flush=True)
    cols = KEY + ["lane"]
    if full.duplicated(cols).any():
        raise ValueError("Duplicate historical boat keys")
    ratings = existing.ratings(full)
    grid = full.groupby(KEY, sort=False)
    eligible = (grid.lane.transform("size").eq(6) & full.lane.between(1, 6)
                & grid.ex_time.transform("count").eq(6))
    df = full.loc[eligible].merge(ratings, on=cols, validate="one_to_one")
    df = df.sort_values(cols).reset_index(drop=True)
    if exhibition is not None:
        df = add_exhibition(df, exhibition)
    for feature in ("rt_s", "rt_f", "rt_m"):
        x = df[feature].to_numpy().reshape(-1, 6)
        df[f"{feature}_dev"] = (x - x.mean(axis=1, keepdims=True)).ravel()
    df["rt_s_rank"] = df.groupby(KEY).rt_s.rank(ascending=False, method="min")
    s = df.rt_s.to_numpy().reshape(-1, 6)
    second, first = np.partition(s, 4, axis=1)[:, -2:].T
    df["rt_s_gap"] = np.where(s >= first[:, None], s - second[:, None], s - first[:, None]).ravel()
    df = existing.flags(df)
    races = df.iloc[::6][KEY + ["wind", "tri", "tri_pay"]].reset_index(drop=True)
    order = pd.Categorical(races.tri, categories=COMBOS).codes
    y = PERMS[np.maximum(order, 0)].copy()
    y[order < 0] = -1
    use = FEATURES + (EXTRA if exhibition is not None else [])
    x = df[use].to_numpy(np.float32).reshape(-1, 6, len(use))
    return races, x, df.toban.to_numpy().reshape(-1, 6), y, order, use


def preprocess(raw, train, columns):
    """Only training dates determine imputation and scaling."""
    clean = np.where(np.isfinite(raw), raw, np.nan)
    n = np.isfinite(clean[train]).sum(axis=(0, 1))
    missing = [f for f, count in zip(columns, n) if not count]
    if missing:
        raise ValueError(f"No usable training values for features: {missing}")
    mean = np.nanmean(clean[train], axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = np.nanstd(clean[train], axis=(0, 1), dtype=np.float64).astype(np.float32)
    z = np.nan_to_num((clean - mean) / np.maximum(std, 1e-6), nan=0)
    return np.clip(z, -8, 8), mean, std


def racer_ids(raw, train):
    roster = pd.Index(np.unique(raw[train]))
    return (roster.get_indexer(raw.flatten()).reshape(raw.shape) + 1).astype(np.int64), roster.to_numpy()


def load_reference(races, directory, manifest):
    """Geometric 50/50 mean of saved NN and GBM mixture predictions."""
    target = pd.MultiIndex.from_frame(races[KEY])
    available = np.ones(len(races), dtype=bool)
    combined = np.zeros((len(races), 120), dtype=np.float32)
    for family in ("nn", "gbm"):
        group = manifest[family]
        if not group:
            raise ValueError(f"Empty model family: {family}")
        for _, _, filename in group:
            if Path(filename).name != filename or not filename.endswith(".npz"):
                raise ValueError(f"Expected a prediction filename: {filename}")
            with np.load(directory / filename, allow_pickle=False) as data:
                keys = pd.MultiIndex.from_arrays([pd.to_datetime(data["date"].astype(str), format="%Y%m%d"),
                                                  data["jcd"], data["rno"]])
                ix = keys.get_indexer(target)
                mask = ix >= 0
                available &= mask
                p = data["C"][ix[mask]].astype(np.float32)
                if p.shape[1:] != (120,) or not np.isfinite(p).all() or np.any(p < 0) or np.any(p.sum(1) <= 0):
                    raise ValueError(f"Invalid probability matrix: {filename}")
                combined[mask] += np.log(np.clip(p, 1e-12, 1)) * (0.5 / len(group))
    combined -= combined.max(axis=1, keepdims=True)
    np.exp(combined, out=combined)
    combined /= combined.sum(axis=1, keepdims=True)
    return combined, available


def tickets(prob):
    """Stable ties use lexicographic boat order."""
    top = np.argsort(-prob, axis=1, kind="stable")[:, :13]
    p = np.take_along_axis(prob, top, axis=1).astype(np.float64)
    weights = p ** 2
    stake = np.maximum(1, np.floor(36 * weights / weights.sum(1, keepdims=True) + 0.5))
    return top, p.sum(1), stake * 100


def top_by_day(dates, conf):
    # Input is sorted by date, venue and race; stable sorting keeps this order for ties.
    ix = np.argsort(-conf, kind="stable")
    ranked = pd.Series(dates.to_numpy()[ix]).groupby(lambda i: dates.iloc[ix[i]], sort=False).cumcount()
    return ix[ranked.to_numpy() < 18]


def summary(races, labels, top, stakes, ix, days):
    hit = top[ix] == labels[ix, None]
    spent = int(stakes[ix].sum())
    payout = int(np.sum((hit * stakes[ix] / 100).sum(1) * races.tri_pay.to_numpy()[ix]))
    return pack(len(ix), int(hit.any(1).sum()), spent, payout, days)


def pack(n, hits, spent, payout, days):
    return dict(n=n, hits=hits, spent=spent, payout=payout, days=days,
                per_day=n / days, hit_rate=hits / n if n else None, roi=payout / spent if spent else None)


def evaluate(races, labels, probs, fold, *, dates=None, published=False):
    top, conf, stakes = tickets(probs)
    valid_from, test_start, test_end = map(pd.Timestamp, dates or FOLDS[fold])
    valid = (races.date < test_start).to_numpy()
    test = ~valid
    days_v = (test_start - valid_from).days
    days_t = (test_end - test_start).days + 1
    # Deployable selector: validation-only cutoff targeted at 18 per calendar day.
    score = np.sort(conf[valid])[::-1]
    threshold = float(score[min(18 * days_v, len(score)) - 1])
    idx = np.flatnonzero(test)
    fixed = idx[top_by_day(races.date.iloc[idx].reset_index(drop=True), conf[idx])]
    return {
        "target18_day_rank_retrospective": summary(races, labels, top, stakes, fixed, days_t),
        "validation_cutoff": summary(races, labels, top, stakes, np.flatnonzero(test & (conf >= threshold)), days_t),
        "validation_threshold": threshold,
        "test_nll": float(-np.log(np.clip(probs[idx, labels[idx]], 1e-12, 1)).mean()),
        **({"published_threshold": summary(
            races, labels, top, stakes, np.flatnonzero(test & (conf >= {"A": .764354, "B": .728519, "main": .725745}[fold])), days_t
        )} if published else {}),
    }


def periods_from(path):
    periods = FOLDS if path is None else json.loads(path.read_text())
    if not isinstance(periods, dict) or not periods:
        raise ValueError("Periods must be a nonempty map of folds to dates")
    for name, values in periods.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid period name: {name}")
        if not isinstance(values, (list, tuple)) or len(values) != 3:
            raise ValueError(f"{name}: expected validation start, test start, test end")
        d = [pd.Timestamp(value) for value in values]
        if not all(isinstance(value, str) and stamp.isoformat() == value + "T00:00:00"
                   for value, stamp in zip(values, d)) or not pd.Timestamp(START) < d[0] < d[1] <= d[2]:
            raise ValueError(f"{name}: invalid or unordered ISO dates")
    return periods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path, help="local features.parquet")
    parser.add_argument("--reference-dir", required=True, type=Path, help="local saved prediction NPZs")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("conditional_reference.json"))
    parser.add_argument("--exhibition", type=Path, help="optional local pre-race exhibition parquet")
    parser.add_argument("--output", required=True, type=Path, help="new experiment output directory")
    parser.add_argument("--periods", type=Path, help="optional local JSON overriding the period map")
    parser.add_argument("--fold", action="append", default=None)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=22)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    manifest = json.loads(args.manifest.read_text())
    periods = periods_from(args.periods)
    folds = args.fold or list(periods)
    if len(set(folds)) != len(folds) or any(f not in periods or f not in manifest for f in folds):
        parser.error("Each requested fold must be unique and present in the periods and manifest")
    windows = sorted(periods[f][1:] for f in folds)
    if any(a[1] >= b[0] for a, b in zip(windows, windows[1:])):
        parser.error("Test windows must not overlap")
    races, raw, racer, y, order, cols = load_features(
        args.features, args.exhibition, end=max(periods[f][-1] for f in folds))
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"feature_names": cols, "exhibition": args.exhibition is not None, "folds": {}}
    for fold in folds:
        v, t, end = map(pd.Timestamp, periods[fold])
        train = np.flatnonzero((races.date < v).to_numpy() & (order >= 0))
        valid = np.flatnonzero(races.date.between(v, t, inclusive="left").to_numpy() & (order >= 0))
        scored = np.flatnonzero(races.date.between(v, end).to_numpy()
                                & races.wind.between(0, 4).to_numpy()
                                & (order >= 0) & races.tri_pay.gt(0).to_numpy())
        ref, match = load_reference(races.iloc[scored], args.reference_dir / fold, manifest[fold])
        count = dict(train=len(train), valid=len(valid), eligible=len(scored),
                     common=int(match.sum()), eligible_test=int((races.date.iloc[scored] >= t).sum()),
                     common_test=int((races.date.iloc[scored[match]] >= t).sum()))
        ix = scored[match]
        if not len(train) or not len(valid) or not np.any(races.date.iloc[ix] < t) or not count["common_test"]:
            raise ValueError(f"{fold}: insufficient chronological data")
        print(f"{fold}: {count}", flush=True)
        x, mean, std = preprocess(raw, train, cols)
        ids, roster = racer_ids(racer, train)
        pl = fit_pl(x[train], y[train])
        nn, training = fit_nn(x, ids, y, train, valid, epochs=args.epochs)
        np.savez_compressed(args.output / f"model_{fold}.npz", feature_names=cols, mean=mean,
                            std=std, roster=roster, pl_coef=pl.coef_)
        torch.save(nn.state_dict(), args.output / f"conditional_nn_{fold}.pt")
        models = dict(current_mix=ref[match], plackett_luce=pl.predict(x[ix]),
                      conditional_nn=nn.predict(x[ix], ids[ix]))
        result = {name: evaluate(races.iloc[ix].reset_index(drop=True), order[ix], p, fold,
                                 dates=periods[fold], published=args.periods is None and name == "current_mix")
                  for name, p in models.items()}
        report["folds"][fold] = dict(validation_start=str(v.date()), test_start=str(t.date()),
                                     test_end=str(end.date()), coverage=count,
                                     training=training, models=result)
        (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"{fold} complete", flush=True)
    modes = ("target18_day_rank_retrospective", "validation_cutoff")
    totals = {}
    for name in models:
        totals[name] = {}
        for mode in modes:
            measures = [f["models"][name][mode] for f in report["folds"].values()]
            totals[name][mode] = pack(*(sum(m[k] for m in measures)
                                        for k in ("n", "hits", "spent", "payout", "days")))
    report["pooled"] = totals
    (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
