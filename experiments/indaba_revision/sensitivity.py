"""Validation-only sensitivity analysis using aligned Z,X,Y NumPy masks."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import baseline as b


VOLUMES = (500, 1000, 2000, 3000, 5000)
DISTANCES = (5, 10, 15, 20, 30, 40)
GRID = [(0, 0), *((v, d) for v in VOLUMES for d in DISTANCES)]
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


def case_scores(raw, truth, spacing):
    if raw.shape != truth.shape or raw.ndim != 3:
        raise ValueError("Expected aligned 3D prediction and reference")
    if len(spacing) != 3 or not np.all(np.isfinite(spacing)) or min(spacing) <= 0:
        raise ValueError("Expected three positive physical spacings")
    components, count = ndi.label(raw > 0, structure=CONNECTIVITY)
    ids = np.arange(1, count + 1)
    sizes = np.bincount(components.ravel(), minlength=count + 1)[1:] * np.prod(spacing)
    distances = np.zeros(count)
    if count > 1:
        largest = int(sizes.argmax()) + 1
        distance_map = ndi.distance_transform_edt(components != largest, sampling=spacing)
        distances = ndi.minimum(distance_map, labels=components, index=ids)
    wt = truth > 0
    overlap = np.bincount(components[wt], minlength=count + 1)[1:] > 0
    reference_components, reference_count = ndi.label(wt, structure=CONNECTIVITY)
    originally_hit = np.bincount(reference_components[raw > 0], minlength=reference_count + 1)[1:] > 0
    measured = {}
    for volume, distance in GRID:
        drop = (sizes < volume) & (distances > distance)
        key = drop.tobytes()
        if key not in measured:
            removed = np.r_[False, drop][components] if drop.any() else np.zeros(raw.shape, dtype=bool)
            filtered = np.where(removed, 0, raw) if drop.any() else raw
            still_hit = np.bincount(reference_components[filtered > 0], minlength=reference_count + 1)[1:] > 0
            measured[key] = dict(
                **b.patient_metrics(filtered, truth, spacing, detailed=True),
                false_WT_components=int((~drop & ~overlap).sum()),
                removed_predictions_overlapping_WT=int((drop & overlap).sum()),
                fully_lost_reference_WT_components=int((originally_hit & ~still_hit).sum()),
                expert_WT_voxels=int(wt.sum()),
                **{f"removed_expert_{region}_voxels": int((removed & np.isin(truth, labels)).sum())
                   for region, labels in b.REGIONS.items()},
            )
        yield dict(volume_mm3=volume, distance_mm=distance, **measured[key])


def summarize(cases):
    rows = []
    for (volume, distance), group in cases.groupby(["volume_mm3", "distance_mm"]):
        result = b.summarize_metrics(group)
        result["macro_dice"] = np.mean([result[f"dice_{region}_mean"] for region in b.REGIONS])
        result["false_WT_components_per_patient"] = group.false_WT_components.mean()
        for column in ("fully_lost_reference_WT_components", "removed_predictions_overlapping_WT",
                       *[f"removed_expert_{region}_voxels" for region in b.REGIONS]):
            result[column] = int(group[column].sum())
        result["removed_expert_WT_percent"] = 100 * group.removed_expert_WT_voxels.sum() / group.expert_WT_voxels.sum()
        rows.append(dict(volume_mm3=volume, distance_mm=distance, **result))
    summary = pd.DataFrame(rows)
    raw = summary.iloc[0]
    summary["eligible"] = (
        summary.volume_mm3.gt(0)
        & summary.hd95_WT_finite_mean_mm.lt(raw.hd95_WT_finite_mean_mm)
        & summary.macro_dice.ge(raw.macro_dice - 0.001)
        & summary.removed_expert_WT_voxels.eq(0)
    )
    for region in b.REGIONS:
        for outcome in ("infinite", "both_empty"):
            column = f"hd95_{region}_{outcome}_n"
            summary["eligible"] &= summary[column].le(raw[column])
    return summary


def plot_grid(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for axis, column, title, cmap in zip(
        axes, ["hd95_WT_finite_mean_mm", "removed_expert_WT_percent"],
        ["Mean finite whole-tumor HD95 (mm)", "Expert whole-tumor voxels removed (%)"],
        ["viridis_r", "magma"],
    ):
        values = summary.loc[summary.volume_mm3.gt(0)].pivot(
            index="volume_mm3", columns="distance_mm", values=column)
        image = axis.imshow(values, cmap=cmap, aspect="auto")
        axis.set(xticks=range(len(values.columns)), xticklabels=values.columns,
                 yticks=range(len(values.index)), yticklabels=values.index,
                 xlabel="Minimum distance (mm)", ylabel="Maximum volume (mm³)", title=title)
        axis.scatter(DISTANCES.index(20), VOLUMES.index(3000), marker="s",
                     facecolors="none", edgecolors="white", linewidths=1.4)
        fig.colorbar(image, ax=axis, shrink=0.8)
    fig.savefig(output / "sensitivity.pdf")
    fig.savefig(output / "sensitivity.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cohort = pd.read_csv(args.cohort)
    if not cohort.patient_id.is_unique:
        raise ValueError("Found duplicate or cross-split patient IDs")
    ids = sorted(cohort.loc[cohort.split.eq("validation"), "patient_id"])
    if len(ids) != 19:
        raise ValueError("Expected the fixed 19-patient validation split")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, patient in enumerate(ids, 1):
        folder = args.cache / patient
        raw = np.load(args.predictions / f"{patient}.npy", allow_pickle=False)
        truth = np.load(folder / "mask.npy", allow_pickle=False)
        x, y, z = json.loads((folder / "metadata.json").read_text())["spacing_mm"]
        rows.extend(dict(patient_id=patient, **row) for row in case_scores(raw, truth, (z, x, y)))
        print(f"Validation sensitivity {index}/{len(ids)}", flush=True)
    cases = pd.DataFrame(rows)
    cases.to_csv(args.out / "per_patient.csv", index=False)
    summary = summarize(cases)
    summary.to_csv(args.out / "summary.csv", index=False)
    eligible = summary.loc[summary.eligible].sort_values(
        ["hd95_WT_finite_mean_mm", "macro_dice", "volume_mm3", "distance_mm"],
        ascending=[True, False, True, False])
    eligible.head(1).to_csv(args.out / "exploratory_selection.csv", index=False)
    plot_grid(summary, args.out)


if __name__ == "__main__":
    main()
