"""Train and compare size-weighted fine-tuning using the existing baseline cache."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import torch

import baseline as b
from baseline_workflow import Project


MAX_MM3 = 1000.0
BOOST = 2.0  # Weight approaches 3 for the smallest components.


def component_weights(mask, voxel_mm3):
    """Keep background at 1 and use the largest boost across WT, TC and ET."""
    weights = np.ones(mask.shape, dtype=np.float16)
    for labels in b.REGIONS.values():
        components, _ = ndi.label(np.isin(mask, labels), structure=np.ones((3, 3, 3)))
        volumes = np.bincount(components.ravel()) * voxel_mm3
        boost = (1 + BOOST * np.clip(1 - volumes / MAX_MM3, 0, 1)).astype(np.float16)
        boost[0] = 1
        np.maximum(weights, boost[components], out=weights)
    return weights


def prepare_weights(train, cache, run_dir):
    root = run_dir / "training_weights"
    root.mkdir(parents=True, exist_ok=True)
    for pid in train.patient_id:
        folder = cache / pid
        mask_path, metadata_path = folder / "mask.npy", folder / "metadata.json"
        weights_path, signature_path = root / f"{pid}.npy", root / f"{pid}.json"
        signature = {"version": 1, "mask": b.file_sha256(mask_path),
                     "metadata": b.file_sha256(metadata_path), "cutoff": MAX_MM3, "boost": BOOST}
        if weights_path.exists() and signature_path.exists():
            if json.loads(signature_path.read_text()) == signature:
                continue
        metadata = json.loads(metadata_path.read_text())
        voxel_mm3 = abs(float(np.linalg.det(np.asarray(metadata["ras_affine"])[:3, :3])))
        if not np.isfinite(voxel_mm3) or voxel_mm3 <= 0:
            raise ValueError("Invalid cached voxel volume")
        mask = np.load(mask_path, mmap_mode="r")
        b.atomic_npy(weights_path, component_weights(mask, voxel_mm3))
        b.atomic_json(signature_path, signature)
    return root


def run_experiment(action, budget=20, project_root=None):
    """Run one independent action: check, train, or compare."""
    project = Project.open(project_root)
    train, validation = project.budgets[budget], project.target_validation
    control_method, method = f"standard_ft_{budget}", f"size_weighted_ft_{budget}"
    control = project.run / control_method / "best.pt"
    run_dir = project.run / method
    candidate = run_dir / "best.pt"
    if action == "check":
        print("Device:", project.device)
        print("Training cache:", b.cache_status(train, project.target_cache)["ready"], "/", len(train))
        print("Validation cache:", b.cache_status(validation, project.target_cache)["ready"], "/", len(validation))
        try:
            print("Source checkpoint:", project._checkpoint("source"))
        except FileNotFoundError:
            print("Source checkpoint: missing")
        for label, path in (("Standard", control), ("Size weighted", candidate)):
            print(f"{label}: {'ready' if path.is_file() else 'missing'} ({path})")
        return

    source = project._checkpoint("source")
    project._require_cache(validation, project.target_cache)
    config = project._config(control_method, train, validation, source if source.exists() else None)
    if not source.is_file() or not control.is_file():
        raise FileNotFoundError(f"Expected source and matched standard checkpoints at {source} and {control}")
    saved = torch.load(control, map_location="cpu", weights_only=True)["config"]
    mismatched = sorted(key for key in saved.keys() | config.keys()
                        if saved.get(key) != config.get(key) and key != "environment")
    if mismatched:
        raise ValueError("Settings differ from the saved standard run: " + ", ".join(mismatched))
    config.update(stage=method, loss="foreground soft Dice + size-weighted cross-entropy",
                  size_weights={"version": 1, "cutoff_mm3": MAX_MM3, "boost": BOOST})

    if action == "train":
        project._require_cache(train, project.target_cache)
        index = b.slice_index(train, project.target_cache)
        weights = prepare_weights(train, project.target_cache, run_dir)
        loader = b.make_loader(index, project.target_cache, config["batch_size"],
                               config["samples_per_epoch"], config["seed"], weight_root=weights)
        try:
            history = b.fit(project._model(), loader, validation, project.target_cache,
                            project.device, run_dir, config, initial_checkpoint=source,
                            resume=(run_dir / "last.pt").is_file())
        finally:
            loader.dataset.open_arrays.clear()
        project.export_model(method)
        return history

    if action != "compare":
        raise ValueError("Choose check, train, or compare")
    if not candidate.is_file():
        raise FileNotFoundError(f"Train the candidate first: {candidate}")
    rows = []
    for name, path in ((control_method, control), (method, candidate)):
        model = project._model()
        b.load_weights(model, path)
        _, summary = b.evaluate(
            model, validation, project.target_cache, project.device,
            batch_size=config["inference_batch_size"], detailed=True,
            output_dir=run_dir / "comparison" / name,
            small_max_mm3=MAX_MM3, small_coverage=project.settings["small_min_coverage"],
            count_false_components=True,
        )
        rows.append({"method": name, **summary})
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "comparison" / "validation_comparison.csv", index=False)
    display = ["method", "macro_dice"]
    for region in b.REGIONS:
        display.extend([f"small_recall_{region}", f"false_components_{region}_per_patient",
                        f"hd95_{region}_finite_mean_mm", f"hd95_{region}_infinite_n"])
    print(table[display].round(4).to_string(index=False))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "compare"))
    parser.add_argument("--budget", type=int, choices=(5, 10, 20), default=20)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    run_experiment(args.action, args.budget, args.project_root)
