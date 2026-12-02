"""Train the 2.5D U-Net with component-balanced small-tumour oversampling."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import torch
from torch.utils.data import DataLoader

import baseline as b
from baseline_workflow import Project
from train_25d import METHOD as CONTROL, initialize_from_2d
from validate_postprocessing import CONNECTIVITY, DISTANT_MAX_MM3, MIN_DISTANCE_MM, run_validation


METHOD = "context_25d_oversampled_ft_20"
SMALL_MM3 = 1000.0


def small_component_slices(index, cache):
    """Map each small 3D WT, TC or ET component to its intersecting slice rows."""
    groups = []
    for patient, rows in index.groupby("patient_id", sort=False):
        folder = cache / patient
        mask = np.load(folder / "mask.npy", mmap_mode="r")
        metadata = json.loads((folder / "metadata.json").read_text())
        voxel_volume = float(np.prod(metadata["spacing_mm"]))
        if not np.isfinite(voxel_volume) or voxel_volume <= 0:
            raise ValueError("Invalid voxel spacing in training cache")
        row_by_slice = rows.set_index("slice").index.get_indexer(np.arange(len(mask)))
        if (row_by_slice < 0).any():
            raise ValueError("A training slice is missing from the index")
        row_by_slice = rows.index.to_numpy()[row_by_slice]
        for labels in b.REGIONS.values():
            components, _ = ndi.label(np.isin(mask, labels), structure=CONNECTIVITY)
            sizes = np.bincount(components.ravel()) * voxel_volume
            for label, bounds in enumerate(ndi.find_objects(components), start=1):
                if bounds is not None and sizes[label] <= SMALL_MM3:
                    section = components[bounds] == label
                    slices = bounds[0].start + np.flatnonzero(section.any(axis=(1, 2)))
                    groups.append(row_by_slice[slices])
    return groups


class SmallComponentSampler(b.BalancedSliceSampler):
    """Draw 50% tumour-free, 25% ordinary positive and 25% component-targeted slices."""

    def __init__(self, index, groups, samples_per_epoch, seed):
        super().__init__(index, samples_per_epoch, seed)
        if not groups or samples_per_epoch < 4:
            raise ValueError("Need small components and at least four samples per epoch")
        self.groups = groups
        self.ordinary = np.setdiff1d(self.positive, np.concatenate(groups))
        if not len(self.ordinary):
            raise ValueError("No ordinary positive slices outside the small-component pool")

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        targeted_count = self.samples_per_epoch // 4
        negative_count = self.samples_per_epoch // 2
        ordinary_count = self.samples_per_epoch - targeted_count - negative_count
        components = rng.integers(len(self.groups), size=targeted_count)
        targeted = [rng.choice(self.groups[i]) for i in components]
        samples = np.concatenate([rng.choice(self.negative, negative_count, replace=True),
                                  rng.choice(self.ordinary, ordinary_count, replace=True), targeted])
        rng.shuffle(samples)
        return iter(samples.tolist())


def check_setup():
    project = Project.open()
    print("Device:", project.device)
    for name, cohort in (("Training", project.budgets[20]), ("Validation", project.target_validation)):
        status = b.cache_status(cohort, project.target_cache)
        print(f"{name} cache: {status['ready']}/{len(cohort)}")
    try:
        print("Source checkpoint:", project._checkpoint("source"))
    except FileNotFoundError:
        print("Source checkpoint: missing")
    for checkpoint in (f"{CONTROL}/best.pt", f"{METHOD}/last.pt"):
        print(checkpoint, "ready" if (project.run / checkpoint).is_file() else "missing")


def train():
    project = Project.open()
    training, validation = project.budgets[20], project.target_validation
    project._require_cache(training, project.target_cache)
    project._require_cache(validation, project.target_cache)
    source = project._checkpoint("source")
    original = torch.load(project.run / CONTROL / "best.pt", map_location="cpu", weights_only=True)["config"]
    config = project._config(CONTROL, training, validation, source)
    config.update(context_radius=1, input_slice_order=[-1, 0, 1],
                  source_initialization="copy center channels, zero neighbor channels")
    mismatch = [key for key in sorted(config.keys() | original.keys())
                if config.get(key) != original.get(key) and key != "environment"]
    if mismatch:
        raise ValueError("Settings differ from the saved 2.5D control: " + ", ".join(mismatch))

    index = b.slice_index(training, project.target_cache)
    groups = small_component_slices(index, project.target_cache)
    sampler = SmallComponentSampler(index, groups, config["samples_per_epoch"], config["seed"])
    print(f"Small-component pool: {len(groups)} region components on "
          f"{len(np.unique(np.concatenate(groups)))} training slices", flush=True)
    config.update(stage=METHOD, sampling="50% negative, 25% other positive, 25% small-component slices",
                  sampling_small_mm3=SMALL_MM3, sampling_connectivity=26,
                  sampling_regions=list(b.REGIONS), sampling_component_count=len(groups))
    dataset = b.SliceDataset(index, project.target_cache, augment=True, context_radius=1)
    loader = DataLoader(dataset, batch_size=config["batch_size"], sampler=sampler,
                        num_workers=0, pin_memory=torch.cuda.is_available())
    folder = project.run / METHOD
    resume = (folder / "last.pt").is_file()
    model = b.UNet2D(config["base_channels"], context_radius=1)
    if not resume:
        initialize_from_2d(model, source)
    try:
        history = b.fit(model, loader, validation, project.target_cache, project.device,
                        folder, config, resume=resume)
    finally:
        dataset.open_arrays.clear()
    project.export_model(METHOD)
    return history


def compare():
    project = Project.open()
    folder = project.run / METHOD
    history = pd.read_csv(folder / "history.csv")
    if int(history.epoch.iloc[-1]) != project.settings["adaptation_epochs"]:
        raise ValueError("Wait for the full training schedule before comparing checkpoints")
    control_dir = project.run / CONTROL / "postprocessing_validation"
    protocol = json.loads((control_dir / "protocol.json").read_text())
    expected = {"split": "target_validation", "distant_volume_lt_mm3": DISTANT_MAX_MM3,
                "distance_gt_mm": MIN_DISTANCE_MM, "connectivity": 26,
                "checkpoint_sha256": b.file_sha256(project.run / CONTROL / "best.pt"),
                "small_component_max_mm3": project.settings["small_max_mm3"],
                "small_component_minimum_coverage": project.settings["small_min_coverage"]}
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError("The saved control used a different validation protocol")
    control = pd.read_csv(control_dir / "summary.csv")
    candidate_dir = folder / "postprocessing_validation"
    candidate_summary = candidate_dir / "summary.csv"
    candidate_protocol = candidate_dir / "protocol.json"
    candidate_expected = {**expected, "checkpoint_sha256": b.file_sha256(folder / "best.pt")}
    stored = json.loads(candidate_protocol.read_text()) if candidate_protocol.is_file() else {}
    if candidate_summary.is_file() and all(stored.get(key) == value for key, value in candidate_expected.items()):
        candidate = pd.read_csv(candidate_summary)
    else:
        candidate = run_validation(METHOD)
    table = pd.concat([control.assign(model=CONTROL), candidate.assign(model=METHOD)], ignore_index=True)
    table = table[table.method.isin(["raw", "volume_and_distance"])].reset_index(drop=True)
    table.to_csv(candidate_dir / "model_comparison.csv", index=False)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "compare", "run"))
    action = parser.parse_args().action
    if action == "run":
        train()
        compare()
    else:
        {"check": check_setup, "train": train, "compare": compare}[action]()
