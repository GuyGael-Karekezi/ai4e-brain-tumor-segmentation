"""Patient-clustered paired comparisons for exported reviewer case scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


RAW, FILTERED = "raw", "volume_and_distance"
SOURCE = "source_only"
TWO, CONTEXT = "standard_ft_20", "context_25d_ft_20"
COMPARISONS = (
    ((SOURCE, RAW), (TWO, RAW)),
    ((TWO, RAW), (TWO, FILTERED)),
    ((CONTEXT, RAW), (CONTEXT, FILTERED)),
    ((TWO, RAW), (CONTEXT, RAW)),
    ((TWO, FILTERED), (CONTEXT, FILTERED)),
    ((SOURCE, FILTERED), (TWO, FILTERED)),
    ((SOURCE, FILTERED), (CONTEXT, FILTERED)),
)


def compare(left, right, metric, rng):
    def matrix(group):
        return group.pivot(index="patient_id", columns="run", values=metric).sort_index()

    a, b = matrix(left), matrix(right)
    if not a.index.equals(b.index) or len(a) != 19:
        raise ValueError("Expected the same 19 paired patients")
    if a.shape[1] > 1 and b.shape[1] > 1 and not a.columns.equals(b.columns):
        raise ValueError("Adapted runs must have matching seeds")
    x, y = a.to_numpy(), b.to_numpy()
    counts = dict(left_infinite=int(np.isinf(x).sum()), right_infinite=int(np.isinf(y).sum()),
                  left_undefined=int(np.isnan(x).sum()), right_undefined=int(np.isnan(y).sum()))
    keep = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
    diff = y[keep] - x[keep]
    result = dict(paired_patients=len(diff), **counts)
    if not len(diff):
        return result
    patient_delta = diff.mean(axis=1)
    bootstrap = patient_delta[rng.integers(len(diff), size=(10000, len(diff)))].mean(axis=1)
    lo, hi = np.quantile(bootstrap, [0.025, 0.975])
    signed = patient_delta if metric.startswith("dice") else -patient_delta
    return dict(**result, delta=patient_delta.mean(), ci_low=lo, ci_high=hi,
                seed_sd=diff.mean(axis=0).std(ddof=1) if diff.shape[1] > 1 else np.nan,
                improved=int((signed > 1e-9).sum()), worsened=int((signed < -1e-9).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewer_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.reviewer_dir.glob("*/*/*/per_patient.csv"))
    if not paths:
        raise FileNotFoundError("No reviewer per-patient exports found")
    cases = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    rng = np.random.default_rng(42)
    rows = []
    for split, group in cases.groupby("split"):
        conditions = group.groupby(["model", "variant"])
        for left, right in COMPARISONS:
            a, b = conditions.get_group(left), conditions.get_group(right)
            for metric in ("dice_WT", "dice_TC", "dice_ET", "hd95_WT_mm", "hd95_TC_mm", "hd95_ET_mm"):
                rows.append(dict(split=split, left="/".join(left), right="/".join(right),
                                 metric=metric, **compare(a, b, metric, rng)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
