"""Compare two prediction-only 3D filters on the standard model's validation split."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import baseline as b
from baseline_workflow import Project


CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
TINY_MM3 = 100.0
DISTANT_MAX_MM3 = 3000.0
MIN_DISTANCE_MM = 20.0
CONTEXT_MODELS = ("context_25d_ft_20", "context_25d_oversampled_ft_20")


def filter_predictions(prediction, spacing):
    """Return the raw mask and both filtered masks, preserving retained tissue labels."""
    variants = {"raw": prediction}
    components, count = ndi.label(prediction > 0, structure=CONNECTIVITY)
    if count <= 1:
        return {**variants, "tiny": prediction, "volume_and_distance": prediction}

    sizes = np.bincount(components.ravel())[1:] * np.prod(spacing)
    largest = int(np.argmax(sizes)) + 1
    distance = ndi.distance_transform_edt(components != largest, sampling=spacing)
    nearest = np.asarray(ndi.minimum(distance, labels=components, index=np.arange(1, count + 1)))
    for method, remove in (
        ("tiny", sizes < TINY_MM3),
        ("volume_and_distance", (sizes < DISTANT_MAX_MM3) & (nearest > MIN_DISTANCE_MM)),
    ):
        remove[largest - 1] = False
        lookup = np.r_[False, remove]
        variants[method] = np.where(lookup[components], 0, prediction)
    return variants


def score_case(prediction, truth, spacing, max_mm3, coverage):
    result = {
        "hd95_WT_mm": b.hd95_mm(prediction > 0, truth > 0, spacing),
        "removed_voxels": 0,
    }
    for region, labels in b.REGIONS.items():
        predicted, reference = np.isin(prediction, labels), np.isin(truth, labels)
        result[f"dice_{region}"] = b.binary_dice(predicted, reference)
        found, total = b.small_component_counts(predicted, reference, spacing, max_mm3, coverage)
        result[f"small_found_{region}"], result[f"small_total_{region}"] = found, total
        if region == "WT":
            components, count = ndi.label(predicted, structure=CONNECTIVITY)
            result["false_components_WT"] = count - np.count_nonzero(np.unique(components[reference]))
    return result


def run_validation(method="standard_ft_20"):
    if method not in ("standard_ft_20", *CONTEXT_MODELS):
        raise ValueError("Choose the standard 2D or three-slice 2.5D checkpoint")
    project = Project.open()
    validation = project.target_validation
    project._require_cache(validation, project.target_cache)
    run = project.run / method
    checkpoint = run / "best.pt"
    model = b.UNet2D(project.settings["base_channels"],
                     context_radius=int(method in CONTEXT_MODELS)).to(project.device)
    b.load_weights(model, checkpoint)
    out = run / "postprocessing_validation"
    out.mkdir(parents=True, exist_ok=True)
    reference_path = (run / "comparison" / method / "per_patient.csv" if method in CONTEXT_MODELS
                      else project.run / "size_weighted_ft_20/comparison/standard_ft_20/per_patient.csv")
    reference = pd.read_csv(reference_path).set_index("patient_id") if reference_path.exists() else None
    rows = []
    for number, pid in enumerate(validation.patient_id, 1):
        folder = project.target_cache / pid
        x, y, z = json.loads((folder / "metadata.json").read_text())["spacing_mm"]
        spacing = (z, x, y)
        truth = np.load(folder / "mask.npy", mmap_mode="r")
        raw = b.predict_patient(model, folder, project.device, project.settings["inference_batch_size"])
        for variant, prediction in filter_predictions(raw, spacing).items():
            if method == "context_25d_oversampled_ft_20" and variant == "tiny":
                continue  # The training comparison uses the previously fixed filter.
            metrics = score_case(prediction, truth, spacing, project.settings["small_max_mm3"],
                                 project.settings["small_min_coverage"])
            if variant == "raw" and reference is not None:
                checks = ["hd95_WT_mm", "false_components_WT", *[f"dice_{r}" for r in b.REGIONS],
                          *[f"small_found_{r}" for r in b.REGIONS]]
                if any(not np.isclose(metrics[k], reference.loc[pid, k], equal_nan=True) for k in checks):
                    raise ValueError("Raw results do not match the saved baseline comparison")
            metrics["removed_voxels"] = int(np.count_nonzero((raw > 0) & (prediction == 0)))
            rows.append({"patient_id": pid, "method": variant, **metrics})
        print(f"Compared validation patient {number}/{len(validation)}", flush=True)

    cases = pd.DataFrame(rows)
    raw = cases[cases.method == "raw"].set_index("patient_id")
    summaries = []
    for variant, group in cases.groupby("method", sort=False):
        group = group.set_index("patient_id").reindex(raw.index)
        hd = group.hd95_WT_mm
        finite = hd[np.isfinite(hd)]
        summary = {"method": variant, "patients": len(group),
                   "hd95_WT_finite_mean_mm": finite.mean(), "hd95_WT_finite_median_mm": finite.median(),
                   "hd95_WT_infinite_n": int(np.isinf(hd).sum()),
                   "hd95_WT_improved_n": int((hd < raw.hd95_WT_mm - 1e-6).sum()),
                   "hd95_WT_worsened_n": int((hd > raw.hd95_WT_mm + 1e-6).sum()),
                   "false_components_WT_per_patient": group.false_components_WT.mean(),
                   "patients_changed": int((group.removed_voxels > 0).sum())}
        for region in b.REGIONS:
            summary[f"dice_{region}"] = group[f"dice_{region}"].mean()
            summary[f"small_found_{region}"] = group[f"small_found_{region}"].sum()
            summary[f"small_total_{region}"] = group[f"small_total_{region}"].sum()
        summary["macro_dice"] = np.mean([summary[f"dice_{region}"] for region in b.REGIONS])
        summaries.append(summary)
    table = pd.DataFrame(summaries)
    cases.to_csv(out / "per_patient.csv", index=False)
    table.to_csv(out / "summary.csv", index=False)
    b.atomic_json(out / "protocol.json", {
        "split": "target_validation", "model": method, "checkpoint_sha256": b.file_sha256(checkpoint),
        "connectivity": 26, "tiny_volume_lt_mm3": TINY_MM3,
        "distant_volume_lt_mm3": DISTANT_MAX_MM3, "distance_gt_mm": MIN_DISTANCE_MM,
        "distance_definition": "minimum voxel-center distance to the largest predicted WT component",
        "small_component_max_mm3": project.settings["small_max_mm3"],
        "small_component_minimum_coverage": project.settings["small_min_coverage"],
    })
    print(table.round(4).to_string(index=False))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("standard_ft_20", *CONTEXT_MODELS), default="standard_ft_20")
    run_validation(parser.parse_args().model)
