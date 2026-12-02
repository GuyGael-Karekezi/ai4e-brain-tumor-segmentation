"""Baseline training runtime consuming caches prepared by the data team.

This module contains no dataset download, extraction, or preprocessing builder.
The cache validation checks the agreed input contract; inference reuses its transform.
"""

from collections import OrderedDict

from pathlib import Path

import hashlib

import json

import math

import os

import random

import shutil

import time

import numpy as np

import pandas as pd

from scipy import ndimage as ndi

import torch

from torch import nn

from torch.utils.data import Dataset, DataLoader, Sampler

MODALITIES = ("t1n", "t1c", "t2w", "t2f")

PREPROCESS_VERSION = "ras-nonzero-zscore-v1"

IMAGE_SHAPE = (155, 4, 240, 240)

MASK_SHAPE = (155, 240, 240)

REGIONS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Remaining nondeterministic kernels are reported instead of silently ignored.
    torch.use_deterministic_algorithms(True, warn_only=True)

def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def read_cohorts(project_root):
    root = Path(project_root)
    manifests = root / "data" / "processed" / "manifests"
    source = pd.read_csv(manifests / "brats_gli_source_splits.csv")
    target = pd.read_csv(manifests / "brats_africa_glioma_splits.csv")
    budgets = {n: pd.read_csv(manifests / f"brats_africa_adaptation_{n}.csv")
               for n in (5, 10, 20)}
    assert len(source) == 1251 and source.patient_id.is_unique
    assert source.subject_id.nunique() == 1133
    assert source.split.value_counts().to_dict() == {"train": 1121, "validation": 130}
    train_subjects = set(source.loc[source.split == "train", "subject_id"])
    assert train_subjects.isdisjoint(source.loc[source.split == "validation", "subject_id"])
    assert len(target) == 95 and target.patient_id.is_unique
    assert target.split.value_counts().to_dict() == {"adaptation": 57, "validation": 19, "test": 19}
    adaptation = set(target.loc[target.split == "adaptation", "patient_id"])
    for n, frame in budgets.items():
        assert frame.patient_id.is_unique and len(frame) == n
        assert set(frame.patient_id) <= adaptation
    assert set(budgets[5].patient_id) <= set(budgets[10].patient_id) <= set(budgets[20].patient_id)
    return source, target, budgets

def valid_cache(patient_dir, require_metadata=True):
    """Header check; full content checks happen while building the slice index."""
    directory = Path(patient_dir)
    try:
        x = np.load(directory / "images.npy", mmap_mode="r")
        y = np.load(directory / "mask.npy", mmap_mode="r")
        valid = x.shape == IMAGE_SHAPE and x.dtype == np.float16
        valid &= y.shape == MASK_SHAPE and y.dtype == np.uint8
        if require_metadata:
            metadata = json.loads((directory / "metadata.json").read_text())
            valid &= metadata["preprocessing"] == PREPROCESS_VERSION
            valid &= metadata["modalities"] == list(MODALITIES)
            affine = np.asarray(metadata["ras_affine"])
            valid &= affine.shape == (4, 4) and np.isfinite(affine).all()
        return bool(valid)
    except (OSError, ValueError, KeyError, TypeError):
        return False

def cache_status(frame, cache_root):
    ready = sum(valid_cache(Path(cache_root) / pid) for pid in frame.patient_id)
    legacy = sum(valid_cache(Path(cache_root) / pid, False) and
                 not valid_cache(Path(cache_root) / pid) for pid in frame.patient_id)
    return {"expected": len(frame), "ready": ready, "legacy_arrays": legacy,
            "missing_or_incomplete": len(frame) - ready}

def slice_index(frame, cache_root):
    """Check every cached voxel and identify positive/negative slices once."""
    records = []
    for pid in frame.patient_id:
        directory = Path(cache_root) / pid
        if not valid_cache(directory):
            raise RuntimeError(f"Build or repair the cache first: {directory}")
        x = np.load(directory / "images.npy", mmap_mode="r")
        y = np.load(directory / "mask.npy", mmap_mode="r")
        for z in range(len(y)):
            if not np.isfinite(x[z]).all() or not np.isin(y[z], [0, 1, 2, 3]).all():
                raise ValueError(f"Invalid cache content: {pid}, slice {z}")
            records.append({"patient_id": pid, "slice": z,
                            "tumor_pixels": int(np.count_nonzero(y[z]))})
    return pd.DataFrame(records)

def atomic_npy(path, array):
    temporary = Path(path).with_name(Path(path).name + ".tmp")
    with open(temporary, "wb") as stream:
        np.save(stream, array)
    os.replace(temporary, path)


def slice_batch(images, start, stop, context_radius=0):
    """Read Z,C,X,Y slices and concatenate neighboring views along C."""
    if context_radius == 0:
        return np.array(images[start:stop], dtype=np.float32, copy=True)
    centers = np.arange(start, min(stop, len(images)))
    return np.concatenate([
        images[np.clip(centers + offset, 0, len(images) - 1)]
        for offset in range(-context_radius, context_radius + 1)
    ], axis=1, dtype=np.float32)



class SliceDataset(Dataset):
    def __init__(self, index, cache_root, augment=False, max_open_patients=8, weight_root=None,
                 context_radius=0):
        self.rows = list(index[["patient_id", "slice"]].itertuples(index=False, name=None))
        self.cache_root = Path(cache_root)
        self.augment = augment
        self.max_open_patients = max_open_patients
        self.open_arrays = OrderedDict()
        self.weight_root = Path(weight_root) if weight_root is not None else None
        self.context_radius = context_radius

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        pid, z = self.rows[item]
        if pid not in self.open_arrays:
            directory = self.cache_root / pid
            self.open_arrays[pid] = (
                np.load(directory / "images.npy", mmap_mode="r"),
                np.load(directory / "mask.npy", mmap_mode="r"),
                np.load(self.weight_root / f"{pid}.npy", mmap_mode="r")
                if self.weight_root is not None else None,
            )
            if len(self.open_arrays) > self.max_open_patients:
                self.open_arrays.popitem(last=False)
        self.open_arrays.move_to_end(pid)
        images, masks, weights = self.open_arrays[pid]
        # Copies protect the read-only mmap from in-place augmentation.
        x = slice_batch(images, int(z), int(z) + 1, self.context_radius)[0]
        y = np.array(masks[int(z)], dtype=np.int64, copy=True)
        w = np.array(weights[int(z)], dtype=np.float32, copy=True) if weights is not None else None
        if self.augment:
            for axis in (1, 2):
                if np.random.random() < 0.5:
                    x = np.flip(x, axis=axis)
                    y = np.flip(y, axis=axis - 1)
                    if w is not None:
                        w = np.flip(w, axis=axis - 1)
            k = np.random.randint(4)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (0, 1))
            if w is not None:
                w = np.rot90(w, k, (0, 1))
            # Intensity changes affect MRI only and preserve zero background.
            foreground = x != 0
            x = x * np.random.uniform(0.9, 1.1)
            x = x + foreground * np.random.uniform(-0.1, 0.1)
        batch = (torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                 torch.from_numpy(np.ascontiguousarray(y)))
        if w is not None:
            return (*batch, torch.from_numpy(np.ascontiguousarray(w)))
        return batch

class BalancedSliceSampler(Sampler):
    """Exactly half positive slices per epoch, replacement allowed; seed+epoch."""
    def __init__(self, index, samples_per_epoch, seed=42):
        self.positive = np.flatnonzero(index.tumor_pixels.to_numpy() > 0)
        self.negative = np.flatnonzero(index.tumor_pixels.to_numpy() == 0)
        if not len(self.positive) or not len(self.negative):
            raise ValueError("Balanced sampling requires positive and negative slices")
        self.samples_per_epoch, self.seed, self.epoch = int(samples_per_epoch), seed, 0

    def __len__(self):
        return self.samples_per_epoch

    def __iter__(self):
        generator = np.random.default_rng(self.seed + self.epoch)
        n = self.samples_per_epoch // 2
        indices = np.concatenate([
            generator.choice(self.positive, n, replace=True),
            generator.choice(self.negative, self.samples_per_epoch - n, replace=True),
        ])
        generator.shuffle(indices)
        return iter(indices.tolist())

def make_loader(index, cache_root, batch_size, samples_per_epoch, seed, augment=True,
                weight_root=None, context_radius=0):
    sampler = BalancedSliceSampler(index, samples_per_epoch, seed)
    # num_workers=0 works in Windows notebooks and allows epoch-boundary RNG restore.
    return DataLoader(SliceDataset(index, cache_root, augment, weight_root=weight_root,
                                   context_radius=context_radius), batch_size=batch_size,
                      sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available())

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True), nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.layers(x)

class UNet2D(nn.Module):
    def __init__(self, base_channels=32, context_radius=0):
        super().__init__()
        self.context_radius = context_radius
        widths = [base_channels * 2**i for i in range(5)]
        self.encoders = nn.ModuleList([ConvBlock(4 * (2 * context_radius + 1), widths[0])] +
            [ConvBlock(widths[i-1], widths[i]) for i in range(1, 5)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(widths[i], widths[i-1], 2, 2)
                                 for i in range(4, 0, -1)])
        self.decoders = nn.ModuleList([ConvBlock(widths[i], widths[i-1]) for i in range(4, 0, -1)])
        self.classifier = nn.Conv2d(widths[0], 4, 1)
        self.feature_channels = widths[0]

    def forward(self, x, return_features=False):
        if x.shape[-1] % 16 or x.shape[-2] % 16:
            raise ValueError("Input height and width must be divisible by 16")
        skips = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x if i == 0 else self.pool(x))
            skips.append(x)
        for up, decoder, skip in zip(self.up, self.decoders, reversed(skips[:-1])):
            x = decoder(torch.cat([up(x), skip], dim=1))
        logits = self.classifier(x)
        return (logits, x) if return_features else logits

def dice_ce_loss(logits, target, pixel_weights=None):
    """Foreground soft Dice + four-class CE, each with weight 1; logits input."""
    logits = logits.float()
    if pixel_weights is None:
        ce = nn.functional.cross_entropy(logits, target.long())
    else:
        ce_map = nn.functional.cross_entropy(logits, target.long(), reduction="none")
        ce = (ce_map * pixel_weights).sum() / pixel_weights.sum()
    probabilities = logits.softmax(dim=1)[:, 1:]
    truth = nn.functional.one_hot(target.long(), num_classes=4).movedim(-1, 1)[:, 1:].float()
    axes = (0, 2, 3)
    intersection = (probabilities * truth).sum(axes)
    denominator = probabilities.sum(axes) + truth.sum(axes)
    dice_loss = 1 - ((2 * intersection + 1e-5) / (denominator + 1e-5)).mean()
    return ce + dice_loss

@torch.inference_mode()
def predict_patient(model, patient_dir, device, batch_size=8):
    model.eval()
    x = np.load(Path(patient_dir) / "images.npy", mmap_mode="r")
    prediction = np.empty((x.shape[0], *x.shape[2:]), dtype=np.uint8)
    for start in range(0, len(x), batch_size):
        batch = torch.from_numpy(slice_batch(x, start, start + batch_size,
                                             getattr(model, "context_radius", 0))).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(batch)
        prediction[start:start+len(batch)] = logits.argmax(1).cpu().numpy().astype(np.uint8)
    return prediction  # Z,X,Y, still in RAS orientation

def binary_dice(prediction, truth):
    denominator = int(prediction.sum()) + int(truth.sum())
    return 1.0 if denominator == 0 else 2 * np.count_nonzero(prediction & truth) / denominator

def hd95_mm(prediction, truth, spacing=(1.0, 1.0, 1.0)):
    """Max of two directed 95th-percentile surface distances, matching MONAI convention."""
    if not prediction.any() and not truth.any():
        return float("nan")  # Undefined boundary; counted separately in the report.
    if not prediction.any() or not truth.any():
        return float("inf")  # A complete miss/false positive, never silently dropped.
    structure = ndi.generate_binary_structure(3, 1)
    pred_surface = prediction ^ ndi.binary_erosion(prediction, structure, border_value=0)
    true_surface = truth ^ ndi.binary_erosion(truth, structure, border_value=0)
    to_truth = ndi.distance_transform_edt(~true_surface, sampling=spacing)[pred_surface]
    to_pred = ndi.distance_transform_edt(~pred_surface, sampling=spacing)[true_surface]
    return float(max(np.percentile(to_truth, 95), np.percentile(to_pred, 95)))

def small_component_counts(prediction, truth, spacing, max_mm3=1000, minimum_coverage=0.1):
    """Provisional definition: 26-connected GT region <=1000 mm3, >=10% covered.

    This is coverage-based recall, not one-to-one lesion matching. Freeze these
    choices with the evaluation teammate before final comparisons.
    """
    labeled, count = ndi.label(truth, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(labeled.ravel())
    total, found = 0, 0
    voxel_mm3 = float(np.prod(spacing))
    for component in range(1, count + 1):
        if sizes[component] * voxel_mm3 <= max_mm3:
            total += 1
            found += np.count_nonzero(prediction & (labeled == component)) / sizes[component] >= minimum_coverage
    return int(found), total

def patient_metrics(prediction, truth, spacing=(1, 1, 1), detailed=False,
                    small_max_mm3=1000, small_coverage=0.1):
    if prediction.shape != truth.shape or prediction.ndim != 3:
        raise ValueError("Metrics require aligned complete 3D volumes")
    result = {}
    for name, values in REGIONS.items():
        pred, reference = np.isin(prediction, values), np.isin(truth, values)
        result[f"dice_{name}"] = binary_dice(pred, reference)
        result[f"gt_present_{name}"] = bool(reference.any())
        if detailed:
            result[f"hd95_{name}_mm"] = hd95_mm(pred, reference, spacing)
            found, total = small_component_counts(pred, reference, spacing, small_max_mm3, small_coverage)
            result[f"small_found_{name}"], result[f"small_total_{name}"] = found, total
            result[f"false_positive_voxels_{name}"] = int(np.count_nonzero(pred & ~reference))
    return result

def summarize_metrics(frame):
    result = {"patients": len(frame)}
    for name in REGIONS:
        result[f"dice_{name}_mean"] = float(frame[f"dice_{name}"].mean())
        present = frame.loc[frame[f"gt_present_{name}"], f"dice_{name}"]
        result[f"dice_{name}_present_mean"] = float(present.mean()) if len(present) else None
        result[f"gt_present_{name}_n"] = len(present)
        if f"hd95_{name}_mm" in frame:
            values = frame[f"hd95_{name}_mm"].to_numpy(float)
            finite = values[np.isfinite(values)]
            result[f"hd95_{name}_finite_mean_mm"] = float(finite.mean()) if len(finite) else None
            result[f"hd95_{name}_finite_n"] = len(finite)
            result[f"hd95_{name}_infinite_n"] = int(np.isinf(values).sum())
            result[f"hd95_{name}_both_empty_n"] = int(np.isnan(values).sum())
            total, found = int(frame[f"small_total_{name}"].sum()), int(frame[f"small_found_{name}"].sum())
            result[f"small_recall_{name}"] = found / total if total else None
            result[f"small_total_{name}"] = total
    result["macro_dice"] = float(np.mean([result[f"dice_{name}_mean"] for name in REGIONS]))
    return result

def evaluate(model, frame, cache_root, device, batch_size=8, detailed=False,
             output_dir=None, save_predictions=False, small_max_mm3=1000, small_coverage=0.1,
             count_false_components=False):
    rows = []
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    if save_predictions and output_dir is None:
        raise ValueError("Set output_dir when saving predictions")
    for pid in frame.patient_id:
        directory = Path(cache_root) / pid
        metadata = json.loads((directory / "metadata.json").read_text())
        # Slices are Z,X,Y; stored spacing is X,Y,Z.
        spacing = metadata["spacing_mm"]
        spacing_zxy = (spacing[2], spacing[0], spacing[1])
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        prediction = predict_patient(model, directory, device, batch_size)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        truth = np.load(directory / "mask.npy", mmap_mode="r")
        rows.append({"patient_id": pid, "inference_seconds": seconds,
                     **patient_metrics(prediction, truth, spacing_zxy, detailed,
                                       small_max_mm3, small_coverage)})
        if count_false_components:
            for name, values in REGIONS.items():
                components, count = ndi.label(np.isin(prediction, values), structure=np.ones((3, 3, 3)))
                overlapping = np.unique(components[np.isin(truth, values)])
                rows[-1][f"false_components_{name}"] = count - np.count_nonzero(overlapping)
        if save_predictions:
            import nibabel as nib
            image = nib.Nifti1Image(np.moveaxis(prediction, 0, -1), np.array(metadata["ras_affine"]))
            image.set_data_dtype(np.uint8)
            nib.save(image, Path(output_dir) / f"{pid}-prediction-RAS.nii.gz")
    metrics = pd.DataFrame(rows)
    summary = summarize_metrics(metrics)
    if count_false_components:
        for name in REGIONS:
            summary[f"false_components_{name}_per_patient"] = float(metrics[f"false_components_{name}"].mean())
    summary["mean_inference_seconds"] = float(metrics.inference_seconds.mean())
    if output_dir is not None:
        metrics.to_csv(Path(output_dir) / "per_patient.csv", index=False)
        atomic_json(Path(output_dir) / "summary.json", summary)
    return metrics, summary

def rng_state():
    state = {"python": random.getstate(), "numpy": np.random.get_state()[1].tolist(),
             "numpy_position": int(np.random.get_state()[2]),
             "numpy_has_gauss": int(np.random.get_state()[3]),
             "numpy_cached_gaussian": float(np.random.get_state()[4]),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state

def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(("MT19937", np.array(state["numpy"], dtype=np.uint32),
                         state["numpy_position"], state["numpy_has_gauss"], state["numpy_cached_gaussian"]))
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])

def save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)

def load_weights(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return checkpoint

def resource_benchmark(model, loader, device, steps=10):
    """Includes loader/augmentation time; uses a disposable model supplied by caller."""
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started, completed = time.perf_counter(), 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            loss = dice_ce_loss(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        completed += 1
        if completed >= steps:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    return {"steps": completed, "seconds_per_step": seconds / completed,
            "estimated_training_seconds_per_epoch": seconds / completed * len(loader),
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else None}

def fit(model, loader, validation_frame, cache_root, device, run_dir, config,
        initial_checkpoint=None, resume=False):
    """Epoch-boundary resume. An interrupted partial epoch is repeated.

    Validation uses every slice of every validation patient. Test data is never
    passed into this function. Fixed-length schedules avoid unequal early stopping.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if last_path.exists() and not resume:
        raise FileExistsError("Run exists: set resume=True or choose a new run directory")
    seed_everything(config["seed"])
    if initial_checkpoint and not resume:
        load_weights(model, initial_checkpoint)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, best, history = 0, -1.0, []
    if resume:
        if not last_path.exists():
            raise FileNotFoundError(f"Nothing to resume: {last_path}")
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        if checkpoint["config"] != config:
            raise ValueError("Resume configuration differs; create a new run instead")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start, best, history = checkpoint["epoch"] + 1, checkpoint["best"], checkpoint["history"]
        restore_rng(checkpoint["rng"])
    if config["samples_per_epoch"] != len(loader.sampler):
        raise ValueError("Loader sampling count differs from saved configuration")
    if config["batch_size"] != loader.batch_size:
        raise ValueError("Loader batch size differs from saved configuration")
    atomic_json(run_dir / "config.json", config)
    for epoch in range(start, config["epochs"]):
        loader.sampler.epoch = epoch
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started, total, examples = time.perf_counter(), 0.0, 0
        epoch_lr = optimizer.param_groups[0]["lr"]
        for step, (x, y, *extra) in enumerate(loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            weights = extra[0].to(device, non_blocking=True) if extra else None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = dice_ce_loss(model(x), y, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(x)
            examples += len(x)
            if step % 100 == 0:
                print(f"Epoch {epoch+1}, step {step}/{len(loader)}, loss={total/examples:.4f}", flush=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - started
        validation_started = time.perf_counter()
        _, summary = evaluate(model, validation_frame, cache_root, device,
                              batch_size=config["inference_batch_size"])
        score = summary["macro_dice"]
        improved = score > best
        best = max(best, score)
        scheduler.step()
        history.append({"epoch": epoch + 1, "loss": total/examples,
                        "validation_macro_dice": score, "learning_rate": epoch_lr,
                        "train_seconds": train_seconds,
                        "validation_seconds": time.perf_counter() - validation_started,
                        "peak_gpu_gib": torch.cuda.max_memory_allocated()/1024**3 if device.type == "cuda" else None})
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "best": best, "history": history,
                 "config": config, "rng": rng_state()}
        # A best checkpoint is complete before the latest epoch is marked committed.
        if improved:
            save_checkpoint(best_path, state)
        save_checkpoint(last_path, state)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"Epoch {epoch+1}: loss={total/examples:.4f}, validation Dice={score:.4f}, best={best:.4f}", flush=True)
    return pd.DataFrame(history)

def plot_patient(model, patient_dir, device, batch_size=8):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    directory = Path(patient_dir)
    x = np.load(directory / "images.npy", mmap_mode="r")
    y = np.load(directory / "mask.npy", mmap_mode="r")
    pred = predict_patient(model, directory, device, batch_size)
    z = int(np.argmax((y > 0).sum((1, 2))))
    cmap = ListedColormap(["black", "red", "gold", "lime"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, title, array in zip(axes, ["FLAIR", "Reference", "Prediction", "Errors"],
                                [x[z, 3], y[z], pred[z], pred[z] != y[z]]):
        if title in ("Reference", "Prediction"):
            ax.imshow(np.rot90(array), cmap=cmap, norm=norm)
        else:
            ax.imshow(np.rot90(array), cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{directory.name}: axial slice {z}; selected using reference for visualization only")
    plt.tight_layout()
    return fig
