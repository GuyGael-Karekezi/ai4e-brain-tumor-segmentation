"""Build the experiment index and aggregate figures from saved numerical records.

No MRI files, masks, prepared arrays or per-patient metrics are read.
Run from experiments/guy-elvis: python scripts/summarize_results.py
"""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
settings = json.loads((ROOT / "baseline_settings.json").read_text())
data_root = Path(settings.get("data_project_root", "../.."))
if not data_root.is_absolute():
    data_root = ROOT / data_root
source_splits = pd.read_csv(data_root / "data/processed/manifests/brats_gli_source_splits.csv")
source_validation = source_splits.loc[source_splits.split == "validation"]
source_config = json.loads((RESULTS / "source/config.json").read_text())
source_summary = json.loads((RESULTS / "source/source_validation/summary.json").read_text())
histories = {}
configs = {}
for method in ("source", "standard_ft_5", "standard_ft_10", "standard_ft_20"):
    histories[method] = pd.read_csv(RESULTS / method / "history.csv")
    configs[method] = json.loads((RESULTS / method / "config.json").read_text())


def selected_epoch(method):
    history = histories[method]
    return int(history.loc[history.validation_macro_dice.idxmax(), "epoch"])


def experiment_row(method, dataset, split, summary, patients, scans):
    model = "source" if method == "source_only" else method
    config = configs[model]
    return {
        "method": method,
        "dataset": dataset,
        "split": split,
        "patients": patients,
        "scans": scans,
        "evaluation_unit": "scan" if dataset == "BraTS-GLI-2023" else "patient",
        "training_cases": 1121 if model == "source" else int(model.rsplit("_", 1)[1]),
        "wt_dice": float(summary["dice_WT_mean"]),
        "tc_dice": float(summary["dice_TC_mean"]),
        "et_dice": float(summary["dice_ET_mean"]),
        "mean_dice": float(summary["macro_dice"]),
        "selected_epoch": selected_epoch(model),
        "epochs_completed": len(histories[model]),
        "seed": int(config["seed"]),
        "checkpoint": f"models/{model}/best.pt",
        "split_manifest": "data/processed/manifests/" + (
            "brats_gli_source_splits.csv" if dataset == "BraTS-GLI-2023" else "brats_africa_glioma_splits.csv"),
        "split_manifest_sha256_at_training": config["manifest_sha256"][
            "brats_gli_source_splits.csv" if dataset == "BraTS-GLI-2023" else "brats_africa_glioma_splits.csv"],
        "notes": (
            "Separate Elvis experiment; source validation averaged over scans grouped by subject in the split."
            if dataset == "BraTS-GLI-2023" else
            "Separate Elvis experiment; same 19 patients within this split across methods; "
            + ("test already evaluated; subsequent test-informed work is exploratory." if split == "test" else
               "validation used for checkpoint selection; 19 validation labels are additional to the training budget.")
        ),
    }


records = [experiment_row("source_only", "BraTS-GLI-2023", "validation", source_summary,
                          int(source_validation.subject_id.nunique()), len(source_validation))]
for filename, split in (("validation_comparison.csv", "validation"), ("test_comparison.csv", "test")):
    comparison = pd.read_csv(RESULTS / filename)
    for _, row in comparison.iterrows():
        records.append(experiment_row(row["method"], "BraTS-Africa", split, row,
                                      int(row["patients"]), int(row["patients"])))
index = pd.DataFrame(records)
assert len(index) == 9
assert index[["wt_dice", "tc_dice", "et_dice", "mean_dice"]].apply(lambda c: c.between(0, 1).all()).all()
assert np.allclose(index.mean_dice, index[["wt_dice", "tc_dice", "et_dice"]].mean(axis=1))
index.to_csv(ROOT / "results.csv", index=False)

# Matplotlib cache is a generated local output, not a tracked project artifact.
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs/.matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

test = pd.read_csv(RESULTS / "test_comparison.csv")
labels = ["Source only", "5 patients", "10 patients", "20 patients"]
figure, axis = plt.subplots(figsize=(7.4, 4.3))
for region, color in (("WT", "#2b6cb0"), ("TC", "#805ad5"), ("ET", "#c53060")):
    axis.plot(labels, test[f"dice_{region}_mean"], marker="o", label=region, color=color)
axis.plot(labels, test.macro_dice, marker="o", linestyle="--", color="#222222", label="Mean Dice")
axis.set(title="African test Dice across label budgets", ylabel="Mean Dice", ylim=(0.60, 0.90))
axis.text(0, -0.22, "Same 19 test patients for every method; one training seed", transform=axis.transAxes, fontsize=9)
axis.grid(alpha=0.2)
axis.legend(ncol=4, fontsize=9)
figure.tight_layout()
figure.savefig(FIGURES / "test_dice_by_budget.png", dpi=160, bbox_inches="tight")
plt.close(figure)

figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for method, label in (("source", "Source"), ("standard_ft_5", "5 patients"),
                       ("standard_ft_10", "10 patients"), ("standard_ft_20", "20 patients")):
    axis = axes[0] if method == "source" else axes[1]
    history = histories[method]
    line, = axis.plot(history.epoch, history.validation_macro_dice, label=label)
    best = history.loc[history.validation_macro_dice.idxmax()]
    axis.scatter(best.epoch, best.validation_macro_dice, color=line.get_color(), s=35, zorder=3)
for axis, title in zip(axes, ("Source validation 130 scans", "African validation 19 patients")):
    axis.set(title=title, xlabel="Epoch", ylabel="Mean Dice")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=9)
figure.suptitle("Validation histories and selected checkpoints")
figure.tight_layout()
figure.savefig(FIGURES / "training_validation_curves.png", dpi=160, bbox_inches="tight")
plt.close(figure)

(FIGURES / "README.md").write_text(
    "# Aggregate baseline figures\n\n"
    "These plots contain aggregate numerical results only, with no MRI images, "
    "masks, patient identifiers or per-patient scores.\n\n"
    "- `test_dice_by_budget.png`: WT, TC, ET and mean Dice on the same 19 test patients.\n"
    "- `training_validation_curves.png`: source and target validation in separate panels; dots mark selected epochs.\n\n"
    "Regenerate from this directory's parent with `python scripts/summarize_results.py`. "
    "Inputs are saved aggregate reports, histories and the shared source split for scan/subject counts.\n",
    encoding="utf-8")
print("Created results.csv with", len(index), "rows")
print("Source validation:", source_validation.subject_id.nunique(), "subjects and", len(source_validation), "scans")
print("Created two aggregate figures in", FIGURES)
