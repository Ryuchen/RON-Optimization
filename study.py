"""Out-of-time prediction and retrospective, bounded candidate screening."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from samples import load


def windows(n):
    """Yield disjoint fit, calibration and test slices within each expanding fold.

    The caller must pass data in ascending assay date order. The first 125
    samples form the initial historical context and receive no test predictions.
    """
    for start in range(125, n, 50):
        yield (
            slice(0, start - 30),
            slice(start - 30, start),
            slice(start, min(start + 50, n)),
        )


def rank_corr(x):
    z = rankdata(x, axis=0)
    z -= z.mean(axis=0)
    return z / np.maximum(np.linalg.norm(z, axis=0), 1e-12)


def select(x, y):
    """Rank eligible tags by the best stability-penalized correlation across targets.

    Both feature selection and imputation statistics are fit-only operations.
    Return source column indices and their corresponding training medians.
    """
    # A tag must remain informative across time blocks, not just on the full sample.
    valid = np.flatnonzero(np.isfinite(x).mean(axis=0) >= 0.9)
    med = np.nanmedian(x[:, valid], axis=0)
    clean = np.where(np.isfinite(x[:, valid]), x[:, valid], med)
    corr = np.array(
        [
            rank_corr(clean[idx]).T @ rank_corr(y[idx])
            for idx in np.array_split(np.arange(len(y)), 3)
        ]
    )
    score = np.max(
        np.maximum(0, abs(corr.mean(axis=0)) - 0.5 * corr.std(axis=0)), axis=1
    )
    z = rank_corr(clean)
    chosen = []
    for j in np.argsort(-score, kind="stable"):
        if score[j] <= 0 or len(chosen) == 18:
            break
        if not chosen or np.max(abs(z[:, chosen].T @ z[:, j])) < 0.85:
            chosen.append(j)
    return valid[chosen], med[chosen]


def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=20))


def trees():
    return ExtraTreesRegressor(
        n_estimators=200, min_samples_leaf=4, random_state=2020, n_jobs=1
    )


def upper_margin(y, observed, predicted, level=0.90):
    """Calibrate a joint one-sided margin on chronologically held-out residuals.

    Training responses y determine the scales. Each calibration observation
    contributes its largest signed normalized residual across the two targets.
    This diagnostic does not establish coverage after candidate selection.
    """
    # Shared one-sided score, with scales determined on fit rows only.
    scale = np.maximum(np.std(y, axis=0), 1e-8)
    score = np.max((observed - predicted) / scale, axis=1)
    k = int(np.ceil((len(score) + 1) * level))
    if k > len(score):
        raise ValueError("Insufficient calibration rows")
    return max(0, np.sort(score)[k - 1]) * scale


def passes(upper, loss):
    return (upper[..., 0] < 0.70 * loss) & (upper[..., 1] <= 5)


def candidates(state, ops, train_state, train_ops, step):
    """Use complete historical patterns only. No imputed point becomes a proposal."""
    if not len(ops) or not np.isfinite(ops).all():
        return np.empty((0, len(ops)))
    ok = np.isfinite(train_ops).all(axis=1)
    dist = np.linalg.norm(
        (state - train_state) / np.maximum(train_state.std(axis=0), 1e-8), axis=1
    )
    nearest = np.argsort(np.where(ok, dist, np.inf))[:10]
    refs = train_ops[nearest[ok[nearest]]]
    delta = refs - ops
    # Stay on the segment from the original point to a historical neighbour.
    denom = np.maximum(1, np.max(abs(delta) / step, axis=1))
    moves = delta / denom[:, None]
    return ops + moves[np.max(abs(moves), axis=1) > 1e-10]


def screen(model, state, ops, train_state, train_ops, step, margin, baseline, ids):
    """Count eligible samples rather than individual candidate configurations.

    Compare the same frozen response surface at unchanged and candidate inputs.
    The observed baseline is reserved for retrospective scoring. Requiring a
    reduction against both references prevents a large residual alone from
    qualifying an unchanged prediction as an improvement.
    """
    batches = [
        candidates(s, o, train_state, train_ops, step)
        for s, o in zip(state, ops, strict=True)
    ]
    lengths = list(map(len, batches))
    summary = {
        "evaluated": 0,
        "nominal": 0,
        "unchanged_also_passed": 0,
        "paired": 0,
        "buffered": 0,
    }
    if not sum(lengths):
        return summary, None
    features = np.column_stack([np.repeat(state, lengths, axis=0), np.vstack(batches)])
    preds = model.predict(features)
    unchanged = model.predict(np.column_stack([state, ops]))
    offset = 0
    trace = None
    for i, n in enumerate(lengths):
        if not n:
            continue
        p = preds[offset : offset + n]
        offset += n
        summary["evaluated"] += 1
        point = passes(p, baseline[i])
        reference = min(baseline[i], unchanged[i, 0])
        summary["nominal"] += int(point.any())
        summary["unchanged_also_passed"] += int(
            point.any() and passes(unchanged[i], baseline[i])
        )
        summary["paired"] += int(passes(p, reference).any())
        summary["buffered"] += int(passes(p + margin, reference).any())
        if ids[i] == 133:
            best = min(
                range(n), key=lambda k: (max(0, p[k, 1] + margin[1] - 5), p[k, 0])
            )
            path = np.linspace(ops[i], batches[i][best], 11)
            curve = model.predict(np.column_stack([np.tile(state[i], (11, 1)), path]))
            trace = {
                "observed_loss": float(baseline[i]),
                "loss_threshold": float(0.7 * reference),
                "predicted_loss_sulfur": curve.tolist(),
                "margin": margin.tolist(),
                "endpoint_pass": bool(passes(curve[-1] + margin, reference)),
            }
    return summary, trace


def errors(y, p):
    return {
        "mae": abs(y - p).mean(axis=0).tolist(),
        "rmse": np.sqrt(((y - p) ** 2).mean(axis=0)).tolist(),
    }


def lag_median(y, test, width=10):
    # Prequential protocol: the previous assay must be available before predicting i.
    return np.array(
        [np.median(y[i - width : i], axis=0) for i in range(test.start, test.stop)]
    )


def run(data):
    folds = []
    truth = []
    outputs = {}
    covered = []
    total = {
        "evaluated": 0,
        "nominal": 0,
        "unchanged_also_passed": 0,
        "paired": 0,
        "buffered": 0,
    }
    sample = None
    y = data.targets
    for fit, cal, test in windows(len(y)):
        cols, med = select(data.process[fit], y[fit])
        x = data.process[:, cols]
        full = np.column_stack([data.state, np.where(np.isfinite(x), x, med)])
        base = data.state
        method = trees().fit(full[fit], y[fit])
        forecasts = {
            "median": np.tile(np.median(y[fit], axis=0), (len(y[test]), 1)),
            "state_ridge": ridge().fit(base[fit], y[fit]).predict(base[test]),
            "selected_ridge": ridge().fit(full[fit], y[fit]).predict(full[test]),
            "state_trees": trees().fit(base[fit], y[fit]).predict(base[test]),
            "selected_trees": method.predict(full[test]),
        }
        forecasts["lag_median"] = lag_median(y, test)
        # Shift both targets by the recent typical residual of the frozen model.
        sequence = np.vstack([method.predict(full[cal]), forecasts["selected_trees"]])
        residuals = y[cal.start : test.stop] - sequence
        forecasts["adaptive_trees"] = forecasts["selected_trees"] + lag_median(
            residuals, slice(len(y[cal]), len(sequence))
        )
        margin = upper_margin(y[fit], y[cal], method.predict(full[cal]))
        coverage = (y[test] <= forecasts["selected_trees"] + margin).all(axis=1)
        covered.extend(coverage)
        counts, trace = screen(
            method,
            base[test],
            x[test],
            base[fit],
            x[fit],
            data.step[cols],
            margin,
            y[test, 0],
            data.ids[test],
        )
        if trace is not None:
            sample = trace
        for key in counts:
            total[key] += counts[key]
        truth.extend(y[test])
        for key, p in forecasts.items():
            outputs.setdefault(key, []).extend(p)
        folds.append(
            {
                "fit_end": data.dates[fit][-1],
                "cal_end": data.dates[cal][-1],
                "test_start": data.dates[test][0],
                "test_end": data.dates[test][-1],
                "selected": data.tags[cols].tolist(),
                "margin": margin.tolist(),
                "coverage": float(coverage.mean()),
                "screen": counts,
                "models": {k: errors(y[test], p) for k, p in forecasts.items()},
            }
        )
    return {
        "audit": data.audit,
        "targets": ["RON loss", "sulfur (ug/g)"],
        "folds": folds,
        "n_test": len(truth),
        "coverage": float(np.mean(covered)),
        "screen": total,
        "sample_133": sample,
        "models": {k: errors(np.array(truth), np.array(p)) for k, p in outputs.items()},
    }


def sensitivity(data):
    from dataclasses import replace

    y = data.targets.copy()
    for sample, pair in data.audit["product_RON"].items():
        mask = data.ids == int(sample)
        y[mask, 0] = data.state[mask, 1] - pair["raw"]
    alt = run(replace(data, targets=y))
    return {
        "models": alt["models"],
        "screen": alt["screen"],
        "coverage": alt["coverage"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    data = load()
    results = run(data)
    results["alternate_product_RON"] = sensitivity(data)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
