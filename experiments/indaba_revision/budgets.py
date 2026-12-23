"""Summarize recorded annotation-budget draws without changing the Dice rule."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t


BUDGETS = (0, 5, 10, 20, 40, 57)
METRICS = ["dice_WT", "dice_TC", "dice_ET"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recorded", type=Path,
                        help="CSV with budget, draw, dice_WT, dice_TC, dice_ET")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    draws = pd.read_csv(args.recorded)
    if draws.duplicated(["budget", "draw"]).any():
        raise ValueError("Expected one mean per budget and draw")
    if set(draws.budget) != set(BUDGETS):
        raise ValueError("All six recorded budgets are required")
    if not draws[METRICS].apply(lambda column: column.between(0, 1).all()).all():
        raise ValueError("Regional Dice must be finite and in [0, 1]")
    source = draws.loc[draws.budget.eq(0)]
    positive = draws.loc[draws.budget.gt(0)]
    if len(source) != 1 or any(len(group) != 3 for _, group in positive.groupby("budget")):
        raise ValueError("Expected one source checkpoint and three draws for each positive budget")
    expected = set(positive.loc[positive.budget.eq(5), "draw"])
    if any(set(group.draw) != expected for _, group in positive.groupby("budget")):
        raise ValueError("Expected the same recorded draw identifiers at each budget")
    draws["macro_dice"] = draws[METRICS].mean(axis=1)
    metrics = [*METRICS, "macro_dice"]
    rows = []
    for budget, group in draws.groupby("budget"):
        for metric in metrics:
            values = group[metric]
            n = len(values)
            sd = values.std()
            half = t.ppf(.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
            rows.append(dict(budget=budget, metric=metric, draws=n,
                             mean=values.mean(), sd=sd, low=values.mean()-half, high=values.mean()+half))
    summary = pd.DataFrame(rows)
    macro = summary.loc[summary.metric.eq("macro_dice")].copy()
    base, full = macro.iloc[0]["mean"], macro.iloc[-1]["mean"]
    target = full - 0.01
    macro["gain_recovered"] = (macro["mean"] - base) / (full - base) if full > base else np.nan
    macro["meets_target"] = macro["mean"].ge(target)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "budget_mean_sd_intervals.csv", index=False)
    macro.to_csv(args.out / "budget_target.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.6, 3.4), layout="constrained")
    ax.plot(macro.budget, macro["mean"], "o-", label="Draw mean")
    ax.fill_between(macro.budget, macro.low, macro.high, alpha=.16, label="Descriptive 95% t interval")
    ax.scatter(draws.budget, draws.macro_dice, s=16, alpha=.55, label="Recorded draw")
    ax.axhline(target, ls="--", color="0.45", label="Full-pool mean − 0.01")
    ax.set(xlabel="Labeled adaptation patients", ylabel="Mean regional Dice", xticks=BUDGETS)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(args.out / "budget_curve.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
