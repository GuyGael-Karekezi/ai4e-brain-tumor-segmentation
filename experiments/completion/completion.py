"""Experiments that finish the project, built on experiments/guy-elvis/baseline.py.

Experiment A  standard fine-tuning at 0, 5, 10, 20, 40 and 57 African patients,
              three nested patient draws per budget (annotation-savings curve).
Experiment B  size-aware ablation at 5, 10 and 20 patients: size-weighted loss,
              refinement head, and both, against standard fine-tuning on the
              same patients, starting weights, updates and selection rule.
Experiment C  post-processing on each run's validation predictions: flip
              test-time augmentation, source-WT fusion, distant-island filter.

The U-Net, preprocessing, balanced sampling, augmentation and training settings
are Elvis's (baseline.py), so standard fine-tuning in draw 0 repeats his runs.
Test patients are only read by final_test(), which refuses to run twice.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "guy-elvis"))

import baseline as b  # noqa: E402
from baseline_inference import preprocess_mri  # noqa: E402

PROTOCOL_PATH = HERE / "protocol.json"
DRAWS_PATH = HERE / "draws.csv"
MANIFESTS = REPO / "data" / "processed" / "manifests"
CONNECTIVITY_26 = np.ones((3, 3, 3), dtype=bool)
SIZE_BINS = (("small", 0.0, 1000.0), ("medium", 1000.0, 10000.0), ("large", 10000.0, float("inf")))

# Frozen before any new experiment. Change only by a deliberate, recorded edit.
DEFAULT_PROTOCOL = {
    "version": 1,
    "frozen_on": "2026-11-28",
    "base_channels": 16,
    "epochs": 20,
    "samples_per_epoch": 2048,
    "batch_size": 4,
    "inference_batch_size": 8,
    "learning_rate": 1e-4,
    "head_learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "gradient_clip": 5.0,
    "base_seed": 42,
    "draws": 3,
    "budgets_A": [5, 10, 20, 40, 57],
    "budgets_B": [5, 10, 20],
    "size_boost_candidates": [2.0, 5.0],
    "tune_budget": 20,
    "size_boost": None,
    "small_max_mm3": 1000.0,
    "found_min_coverage": 0.1,
    "island_min_mm3": 1000.0,
    "checkpoint_metric": "validation macro Dice (mean of WT/TC/ET patient Dice)",
    "boost_selection": "higher validation macro Dice at tune_budget patients, draw 0; ties -> smaller boost",
    "variants": {
        "standard": {"head": False, "size_weights": False, "frozen_base": False, "loss": "dice_ce"},
        "size_weight": {"head": False, "size_weights": True, "frozen_base": False, "loss": "dice_ce"},
        "head": {"head": True, "size_weights": False, "frozen_base": False, "loss": "dice_ce"},
        "head_size": {"head": True, "size_weights": True, "frozen_base": False, "loss": "dice_ce"},
        "pilot_head": {"head": True, "size_weights": False, "frozen_base": True, "loss": "pilot_balanced_ce"},
    },
}


# --------------------------------------------------------------------------- utilities
def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_protocol(path=PROTOCOL_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def protocol_sha(path=PROTOCOL_PATH):
    return b.file_sha256(path)


def read_target():
    target = pd.read_csv(MANIFESTS / "brats_africa_glioma_splits.csv")
    assert len(target) == 95 and target.patient_id.is_unique
    assert target.split.value_counts().to_dict() == {"adaptation": 57, "validation": 19, "test": 19}
    return target


# --------------------------------------------------------------------------- patient draws
def make_draws(target, n_draws=3, seed=2026):
    """Nested orders of the 57 adaptation patients; budget n = first n patients.

    Draw 0 keeps the data team's fixed 5 within 10 within 20 groups, so its
    standard fine-tuning repeats Elvis's runs. Other draws interleave imaging
    centres in proportion to their size, so every prefix is roughly stratified.
    """
    pool = target.loc[target.split == "adaptation", ["patient_id", "center"]].reset_index(drop=True)
    centers = dict(zip(pool.patient_id, pool.center))
    fixed = [pd.read_csv(MANIFESTS / f"brats_africa_adaptation_{n}.csv").patient_id.tolist() for n in (5, 10, 20)]
    rows = []
    for draw in range(n_draws):
        rng = np.random.default_rng(seed + draw)
        start = []
        if draw == 0:
            for group in fixed:
                start += [pid for pid in group if pid not in start]
        rest = [pid for pid in pool.patient_id if pid not in start]
        keyed = []
        for center in sorted({centers[p] for p in rest}):
            members = [p for p in rest if centers[p] == center]
            members = [members[i] for i in rng.permutation(len(members))]
            for rank, pid in enumerate(members):
                keyed.append(((rank + rng.random()) / len(members), pid))
        order = start + [pid for _, pid in sorted(keyed)]
        assert sorted(order) == sorted(pool.patient_id)
        rows += [{"draw": draw, "position": i + 1, "patient_id": pid, "center": centers[pid]}
                 for i, pid in enumerate(order)]
    return pd.DataFrame(rows)


def budget_ids(draws, draw, budget):
    frame = draws.loc[draws.draw == draw].sort_values("position")
    ids = frame.patient_id.head(budget).tolist()
    assert len(ids) == budget
    return ids


def write_plan(force=False):
    """Write protocol.json and draws.csv once; commit both before running anything."""
    if (PROTOCOL_PATH.exists() or DRAWS_PATH.exists()) and not force:
        raise FileExistsError("Protocol already frozen; pass force=True only for a recorded change")
    b.atomic_json(PROTOCOL_PATH, DEFAULT_PROTOCOL)
    draws = make_draws(read_target(), DEFAULT_PROTOCOL["draws"])
    draws.to_csv(DRAWS_PATH, index=False)
    return draws


def set_size_boost(boost):
    protocol = load_protocol()
    if protocol["size_boost"] is not None and protocol["size_boost"] != boost:
        raise ValueError(f"size_boost already set to {protocol['size_boost']}")
    if boost not in protocol["size_boost_candidates"]:
        raise ValueError("Choose one of the declared candidates")
    protocol["size_boost"] = float(boost)
    b.atomic_json(PROTOCOL_PATH, protocol)
    return protocol


# --------------------------------------------------------------------------- tasks
def run_id(variant, budget, draw, boost=None):
    if budget == 0:
        return "standard_b00"  # the source model, no African labels; one per protocol
    name = f"{variant}_b{budget:02d}_d{draw}"
    return name + (f"_k{boost:g}" if boost is not None else "")


def tasks_for_stage(protocol, stage, experiments=None):
    """Stage 1 needs no tuning result; stage 2 needs protocol['size_boost'].

    experiments filters by purpose, e.g. ["A"] for the label-efficiency curve only.
    """
    draws = range(protocol["draws"])
    tasks = []
    if stage == 1:
        for k in protocol["size_boost_candidates"]:  # tuning first: stage 2 waits on it
            tasks.append(dict(variant="size_weight", budget=protocol["tune_budget"], draw=0, boost=k, purpose="tune"))
        tasks.append(dict(variant="pilot_head", budget=protocol["tune_budget"], draw=0, boost=None, purpose="diagnosis"))
        tasks.append(dict(variant="standard", budget=0, draw=0, boost=None, purpose="A"))
        for budget in protocol["budgets_A"]:
            for draw in draws:
                tasks.append(dict(variant="standard", budget=budget, draw=draw, boost=None, purpose="A"))
        for budget in protocol["budgets_B"]:
            for draw in draws:
                tasks.append(dict(variant="head", budget=budget, draw=draw, boost=None, purpose="B"))
    elif stage == 2:
        k = protocol["size_boost"]
        if k is None:
            raise ValueError("Set the size boost from the stage 1 tuning runs first")
        for variant in ("size_weight", "head_size"):
            for budget in protocol["budgets_B"]:
                for draw in draws:
                    if (variant, budget, draw) == ("size_weight", protocol["tune_budget"], 0):
                        continue  # already trained as a stage 1 tuning run
                    tasks.append(dict(variant=variant, budget=budget, draw=draw, boost=k, purpose="B"))
    else:
        raise ValueError("stage must be 1 or 2")
    seen, unique = set(), []
    for task in tasks:
        task["run_id"] = run_id(task["variant"], task["budget"], task["draw"], task["boost"])
        if task["run_id"] not in seen:
            seen.add(task["run_id"])
            unique.append(task)
    if experiments:
        unique = [task for task in unique if task["purpose"] in set(experiments)]
    return unique


def shard(tasks, index, count):
    if not 0 <= index < count:
        raise ValueError("shard index must be in [0, count)")
    return tasks[index::count]


# --------------------------------------------------------------------------- data cache
def index_raw(raw_root):
    found = {}
    for path in Path(raw_root).rglob("*-t1n.nii.gz"):
        found[path.name[: -len("-t1n.nii.gz")]] = path.parent
    return found


def build_patient_cache(raw_dir, patient_id, out_dir):
    """Elvis's cache contract from raw BraTS NIfTI files (ras-nonzero-zscore-v1)."""
    import nibabel as nib

    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    paths = {m: raw_dir / f"{patient_id}-{m}.nii.gz" for m in b.MODALITIES}
    images, affine = preprocess_mri(paths)  # (4, X, Y, Z), float16-rounded float32
    seg = nib.as_closest_canonical(nib.load(raw_dir / f"{patient_id}-seg.nii.gz"))
    if not np.allclose(seg.affine, affine, atol=1e-4):
        raise ValueError(f"Mask is not aligned with the MRI: {patient_id}")
    mask = np.rint(np.asanyarray(seg.dataobj)).astype(np.uint8)
    if not set(np.unique(mask)) <= {0, 1, 2, 3}:
        raise ValueError(f"Unexpected mask labels: {patient_id}")
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    np.save(temporary / "images.npy", np.moveaxis(images, -1, 0).astype(np.float16))
    np.save(temporary / "mask.npy", np.moveaxis(mask, -1, 0))
    spacing = [float(v) for v in seg.header.get_zooms()[:3]]
    b.atomic_json(temporary / "metadata.json", {
        "preprocessing": b.PREPROCESS_VERSION, "modalities": list(b.MODALITIES),
        "ras_affine": np.asarray(affine).tolist(), "spacing_mm": spacing})
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(temporary, out_dir)
    if not b.valid_cache(out_dir):
        raise RuntimeError(f"Cache check failed: {out_dir}")


def prepare_cache(patient_ids, raw_root, cache_root, log=print):
    raw = index_raw(raw_root)
    missing = [pid for pid in patient_ids if pid not in raw]
    if missing:
        raise FileNotFoundError(f"{len(missing)} patients not under {raw_root}, e.g. {missing[:3]}")
    built = 0
    for i, pid in enumerate(patient_ids, 1):
        out = Path(cache_root) / pid
        if b.valid_cache(out):
            continue
        build_patient_cache(raw[pid], pid, out)
        built += 1
        if built % 10 == 0 or i == len(patient_ids):
            log(f"Cache: {i}/{len(patient_ids)} patients ready")
    return built


def volume_zxy_spacing(directory):
    spacing = json.loads((Path(directory) / "metadata.json").read_text())["spacing_mm"]
    return (spacing[2], spacing[0], spacing[1])


def size_weight_map(mask, spacing, max_mm3, boost):
    """1 everywhere; voxels of small WT/TC/ET components get 1 + boost * (1 - volume / max)."""
    weights = np.ones(mask.shape, dtype=np.float32)
    voxel = float(np.prod(spacing))
    for labels in b.REGIONS.values():
        components, count = ndi.label(np.isin(mask, labels), structure=CONNECTIVITY_26)
        if not count:
            continue
        volume = np.bincount(components.ravel()) * voxel
        factor = np.ones(count + 1, dtype=np.float32)
        small = volume <= max_mm3
        small[0] = False
        factor[small] = 1.0 + boost * (1.0 - volume[small] / max_mm3)
        np.maximum(weights, factor[components], out=weights)
    return weights


def ensure_weight_maps(patient_ids, cache_root, max_mm3, boost):
    name = f"size_weights_k{boost:g}.npy"
    for pid in patient_ids:
        directory = Path(cache_root) / pid
        path = directory / name
        if path.exists():
            continue
        mask = np.load(directory / "mask.npy")
        weights = size_weight_map(mask, volume_zxy_spacing(directory), max_mm3, boost)
        temporary = path.with_name(path.name + ".tmp.npy")
        np.save(temporary, weights.astype(np.float16))
        os.replace(temporary, path)
    return name


# --------------------------------------------------------------------------- model and loss
class RefinedUNet(nn.Module):
    """Elvis's U-Net, optionally plus a zero-initialised residual refinement head.

    The head sees the U-Net's last decoder features and its class probabilities
    and adds a correction to the logits. At initialisation the correction is
    exactly zero, so the wrapped model starts identical to its base.
    """

    def __init__(self, base_channels, use_head):
        super().__init__()
        self.base = b.UNet2D(base_channels)
        self.use_head = use_head
        if use_head:
            channels = self.base.feature_channels + 4
            self.head = nn.Sequential(
                nn.Conv2d(channels, 32, 3, padding=1), nn.LeakyReLU(0.01, inplace=True),
                nn.Conv2d(32, 4, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        logits, features = self.base(x, return_features=True)
        if not self.use_head:
            return logits
        probabilities = logits.float().softmax(dim=1).to(features.dtype)
        return logits + self.head(torch.cat([features, probabilities], dim=1))


def load_source_weights(model, checkpoint_path):
    """Accepts Elvis's best.pt ({'model': state}) or a portable weights.pt (state only)."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = state["model"] if isinstance(state, dict) and "model" in state else state
    model.base.load_state_dict(state)


def segmentation_loss(logits, target, weights=None):
    """Foreground soft Dice + cross-entropy, as baseline.dice_ce_loss.

    With weights, the cross-entropy is a weighted mean over all pixels, so the
    loss equals Elvis's exactly when every weight is 1.
    """
    logits = logits.float()
    ce = F.cross_entropy(logits, target.long(), reduction="none")
    if weights is None:
        ce_term = ce.mean()
    else:
        weights = weights.float()
        ce_term = (ce * weights).sum() / weights.sum().clamp_min(1e-6)
    probabilities = logits.softmax(dim=1)[:, 1:]
    truth = F.one_hot(target.long(), num_classes=4).movedim(-1, 1)[:, 1:].float()
    axes = (0, 2, 3)
    intersection = (probabilities * truth).sum(axes)
    denominator = probabilities.sum(axes) + truth.sum(axes)
    dice_loss = 1 - ((2 * intersection + 1e-5) / (denominator + 1e-5)).mean()
    return ce_term + dice_loss


def pilot_balanced_loss(logits, target):
    """The midterm pilot's loss: Dice+CE plus 0.25 x mean of tumour CE and background CE."""
    main = segmentation_loss(logits, target)
    ce = F.cross_entropy(logits.float(), target.long(), reduction="none")
    foreground = (target != 0).float()
    background = 1.0 - foreground
    background_ce = (ce * background).sum() / background.sum().clamp_min(1.0)
    if foreground.sum() > 0:
        foreground_ce = (ce * foreground).sum() / foreground.sum()
        auxiliary = 0.5 * (foreground_ce + background_ce)
    else:
        auxiliary = background_ce
    return main + 0.25 * auxiliary


# --------------------------------------------------------------------------- training data
class TrainSlices(Dataset):
    """Same slices and augmentation draws as baseline.SliceDataset, plus a weight map."""

    def __init__(self, index, cache_root, weight_name=None, max_open_patients=8):
        self.rows = list(index[["patient_id", "slice"]].itertuples(index=False, name=None))
        self.cache_root, self.weight_name = Path(cache_root), weight_name
        self.max_open, self.open = max_open_patients, {}

    def __len__(self):
        return len(self.rows)

    def _arrays(self, pid):
        if pid not in self.open:
            directory = self.cache_root / pid
            weights = (np.load(directory / self.weight_name, mmap_mode="r")
                       if self.weight_name else None)
            self.open[pid] = (np.load(directory / "images.npy", mmap_mode="r"),
                              np.load(directory / "mask.npy", mmap_mode="r"), weights)
            if len(self.open) > self.max_open:
                self.open.pop(next(iter(self.open)))
        return self.open[pid]

    def __getitem__(self, item):
        pid, z = self.rows[item]
        images, masks, weights = self._arrays(pid)
        x = np.array(images[int(z)], dtype=np.float32, copy=True)
        y = np.array(masks[int(z)], dtype=np.int64, copy=True)
        w = (np.array(weights[int(z)], dtype=np.float32, copy=True)
             if weights is not None else np.ones(y.shape, dtype=np.float32))
        for axis in (1, 2):
            if np.random.random() < 0.5:
                x, y, w = np.flip(x, axis=axis), np.flip(y, axis=axis - 1), np.flip(w, axis=axis - 1)
        k = np.random.randint(4)
        x, y, w = np.rot90(x, k, (1, 2)), np.rot90(y, k, (0, 1)), np.rot90(w, k, (0, 1))
        foreground = x != 0
        x = x * np.random.uniform(0.9, 1.1)
        x = x + foreground * np.random.uniform(-0.1, 0.1)
        return (torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(y)),
                torch.from_numpy(np.ascontiguousarray(w)))


def make_train_loader(index, cache_root, protocol, seed, weight_name):
    sampler = b.BalancedSliceSampler(index, protocol["samples_per_epoch"], seed)
    return DataLoader(TrainSlices(index, cache_root, weight_name), batch_size=protocol["batch_size"],
                      sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available())


# --------------------------------------------------------------------------- prediction and metrics
@torch.inference_mode()
def predict_volume(model, directory, device, batch_size=8, tta=False):
    """Z x X x Y labels; tta averages softmax over the identity and three flips."""
    model.eval()
    x = np.load(Path(directory) / "images.npy", mmap_mode="r")
    prediction = np.empty((x.shape[0], *x.shape[2:]), dtype=np.uint8)
    flips = ((), (-1,), (-2,), (-2, -1)) if tta else ((),)
    for start in range(0, len(x), batch_size):
        batch = torch.from_numpy(np.array(x[start:start + batch_size], dtype=np.float32)).to(device)
        total = 0
        for dims in flips:
            view = batch.flip(dims) if dims else batch
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(view)
            probabilities = logits.float().softmax(dim=1)
            total = total + (probabilities.flip(dims) if dims else probabilities)
        prediction[start:start + len(batch)] = total.argmax(1).cpu().numpy().astype(np.uint8)
    return prediction


def crop_to_union(pred, ref, margin=2):
    """Bounding box of pred | ref plus a margin; metrics are unchanged, only faster."""
    union = pred | ref
    if not union.any():
        return pred, ref
    coords = np.nonzero(union)
    box = tuple(slice(max(int(c.min()) - margin, 0), min(int(c.max()) + margin + 1, size))
                for c, size in zip(coords, union.shape))
    return pred[box], ref[box]


def region_metrics(pred, ref, spacing, min_coverage=0.1):
    pred, ref = crop_to_union(pred, ref)
    tp = int(np.count_nonzero(pred & ref))
    n_pred, n_ref = int(pred.sum()), int(ref.sum())
    result = {
        "dice": 1.0 if n_pred + n_ref == 0 else 2 * tp / (n_pred + n_ref),
        "hd95_mm": b.hd95_mm(pred, ref, spacing),
        "sensitivity": tp / n_ref if n_ref else float("nan"),
        "precision": tp / n_pred if n_pred else float("nan"),
        "volume_ratio": n_pred / n_ref if n_ref else float("nan"),
    }
    voxel = float(np.prod(spacing))
    labeled, count = ndi.label(ref, structure=CONNECTIVITY_26)
    sizes = np.bincount(labeled.ravel(), minlength=count + 1)
    covered = np.bincount(labeled[pred], minlength=count + 1)
    volumes = sizes * voxel
    for name, low, high in SIZE_BINS:
        ids = [c for c in range(1, count + 1) if low < volumes[c] <= high]
        result[f"{name}_total"] = len(ids)
        result[f"{name}_found"] = int(sum(covered[c] / sizes[c] >= min_coverage for c in ids))
    predicted, n_components = ndi.label(pred, structure=CONNECTIVITY_26)
    touching = np.bincount(predicted[ref], minlength=n_components + 1)
    result["false_alarm_components"] = int(np.count_nonzero(touching[1:] == 0))
    return result


def patient_metrics(prediction, truth, spacing, min_coverage=0.1):
    row = {"wt_volume_mm3": float(np.count_nonzero(truth) * np.prod(spacing))}
    for name, labels in b.REGIONS.items():
        pred, ref = np.isin(prediction, labels), np.isin(truth, labels)
        row[f"gt_present_{name}"] = bool(ref.any())
        for key, value in region_metrics(pred, ref, spacing, min_coverage).items():
            row[f"{key}_{name}"] = value
    row["macro_dice"] = float(np.mean([row[f"dice_{r}"] for r in b.REGIONS]))
    return row


def summarize_patients(frame):
    summary = {"patients": len(frame), "macro_dice": float(frame.macro_dice.mean())}
    for r in b.REGIONS:
        summary[f"dice_{r}"] = float(frame[f"dice_{r}"].mean())
        hd = frame[f"hd95_mm_{r}"].to_numpy(float)
        finite = hd[np.isfinite(hd)]
        summary[f"hd95_{r}_finite_mean_mm"] = float(finite.mean()) if len(finite) else None
        summary[f"hd95_{r}_infinite_n"] = int(np.isinf(hd).sum())
        for key in ("sensitivity", "precision", "volume_ratio"):
            values = frame[f"{key}_{r}"].to_numpy(float)
            summary[f"{key}_{r}"] = float(np.nanmean(values)) if np.isfinite(values).any() else None
        summary[f"false_alarm_components_{r}_per_patient"] = float(frame[f"false_alarm_components_{r}"].mean())
        for name, _, _ in SIZE_BINS:
            total = int(frame[f"{name}_total_{r}"].sum())
            found = int(frame[f"{name}_found_{r}"].sum())
            summary[f"{name}_recall_{r}"] = found / total if total else None
            summary[f"{name}_total_{r}"] = total
    return summary


def evaluate_predictions(predictions, patient_ids, cache_root, min_coverage, out_dir=None):
    rows = []
    for pid in patient_ids:
        directory = Path(cache_root) / pid
        truth = np.load(directory / "mask.npy")
        rows.append({"patient_id": pid,
                     **patient_metrics(predictions[pid], truth, volume_zxy_spacing(directory), min_coverage)})
    frame = pd.DataFrame(rows)
    summary = summarize_patients(frame)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out_dir / "per_patient.csv", index=False)
        b.atomic_json(out_dir / "summary.json", summary)
    return frame, summary


def quick_validation_dice(model, patient_ids, cache_root, device, batch_size):
    scores = []
    for pid in patient_ids:
        directory = Path(cache_root) / pid
        prediction = predict_volume(model, directory, device, batch_size)
        truth = np.load(directory / "mask.npy", mmap_mode="r")
        scores.append(np.mean([b.binary_dice(np.isin(prediction, v), np.isin(truth, v))
                               for v in b.REGIONS.values()]))
    return float(np.mean(scores))


# --------------------------------------------------------------------------- post-processing (Experiment C)
def labels_from_regions(wt, tc, et):
    tc, et = tc & wt, et & tc & wt
    labels = np.zeros(wt.shape, dtype=np.uint8)
    labels[wt], labels[tc], labels[et] = 2, 1, 3
    return labels


def fuse_with_source(adapted, source):
    """Source model's whole-tumour outline, adapted model's core and enhancing tumour."""
    return labels_from_regions(source > 0, np.isin(adapted, (1, 3)), adapted == 3)


def remove_distant_islands(adapted, source, spacing, min_mm3):
    """Drop adapted WT components larger than min_mm3 that never touch the source WT."""
    components, count = ndi.label(adapted > 0, structure=CONNECTIVITY_26)
    if not count:
        return adapted.copy()
    voxel = float(np.prod(spacing))
    sizes = np.bincount(components.ravel(), minlength=count + 1) * voxel
    touches = np.bincount(components[source > 0], minlength=count + 1) > 0
    drop = (sizes > min_mm3) & ~touches
    drop[0] = False
    filtered = adapted.copy()
    filtered[drop[components]] = 0
    return filtered


# --------------------------------------------------------------------------- running one task
class Context:
    """Paths, cohort and device shared by every task in a session."""

    def __init__(self, cache_root, runs_root, source_checkpoint, device=None, protocol_path=PROTOCOL_PATH):
        self.cache_root, self.runs_root = Path(cache_root), Path(runs_root)
        self.source_checkpoint = Path(source_checkpoint)
        self.protocol = load_protocol(protocol_path)
        self.protocol_sha = protocol_sha(protocol_path)
        self.draws = pd.read_csv(DRAWS_PATH)
        self.target = read_target()
        self.validation_ids = sorted(self.target.loc[self.target.split == "validation", "patient_id"])
        self.test_ids = sorted(self.target.loc[self.target.split == "test", "patient_id"])
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not self.source_checkpoint.is_file():
            raise FileNotFoundError(f"Source checkpoint not found: {self.source_checkpoint}")

    def development_ids(self):
        return sorted(self.target.loc[self.target.split != "test", "patient_id"])

    def model(self, variant):
        spec = self.protocol["variants"][variant]
        model = RefinedUNet(self.protocol["base_channels"], spec["head"])
        load_source_weights(model, self.source_checkpoint)
        return model.to(self.device)


def save_predictions(predictions, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for pid, prediction in predictions.items():
        np.savez_compressed(out_dir / f"{pid}.npz", prediction=prediction)


def load_predictions(out_dir, patient_ids):
    loaded = {}
    for pid in patient_ids:
        with np.load(Path(out_dir) / f"{pid}.npz") as saved:
            loaded[pid] = saved["prediction"]
    return loaded


def source_predictions(ctx, log=print):
    """Source model on the validation patients (budget 0); cached under the runs folder."""
    run_dir = ctx.runs_root / "standard_b00"
    pred_dir = run_dir / "predictions_val"
    if (run_dir / "DONE").exists():
        return load_predictions(pred_dir, ctx.validation_ids)
    model = ctx.model("standard")
    started = time.perf_counter()
    predictions = {pid: predict_volume(model, ctx.cache_root / pid, ctx.device,
                                       ctx.protocol["inference_batch_size"]) for pid in ctx.validation_ids}
    coverage = ctx.protocol["found_min_coverage"]
    evaluate_predictions(predictions, ctx.validation_ids, ctx.cache_root, coverage, run_dir / "val")
    tta = {pid: predict_volume(model, ctx.cache_root / pid, ctx.device,
                               ctx.protocol["inference_batch_size"], tta=True) for pid in ctx.validation_ids}
    evaluate_predictions(tta, ctx.validation_ids, ctx.cache_root, coverage, run_dir / "val_tta")
    save_predictions(predictions, pred_dir)
    b.atomic_json(run_dir / "config.json", {
        "run_id": "standard_b00", "variant": "standard", "budget": 0, "draw": None, "purpose": "A",
        "protocol_sha256": ctx.protocol_sha, "source_checkpoint_sha256": b.file_sha256(ctx.source_checkpoint),
        "seconds": time.perf_counter() - started, "finished": utc_now()})
    (run_dir / "DONE").write_text(utc_now())
    log("Source model evaluated on validation (budget 0).")
    return predictions


def run_task(task, ctx, log=print):
    """Train, select by validation Dice, then evaluate with full metrics and Experiment C."""
    if task["budget"] == 0:
        source_predictions(ctx, log)
        return
    protocol, device = ctx.protocol, ctx.device
    spec = protocol["variants"][task["variant"]]
    run_dir = ctx.runs_root / task["run_id"]
    if (run_dir / "DONE").exists():
        log(f"{task['run_id']}: already done, skipped")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    seed = protocol["base_seed"] + task["draw"]
    train_ids = budget_ids(ctx.draws, task["draw"], task["budget"])
    weight_name = None
    if spec["size_weights"]:
        weight_name = ensure_weight_maps(train_ids, ctx.cache_root, protocol["small_max_mm3"], task["boost"])

    b.seed_everything(seed)
    model = ctx.model(task["variant"])
    if spec["frozen_base"]:
        for parameter in model.base.parameters():
            parameter.requires_grad_(False)
    groups = []
    if not spec["frozen_base"]:
        groups.append({"params": list(model.base.parameters()), "lr": protocol["learning_rate"]})
    if spec["head"]:
        groups.append({"params": list(model.head.parameters()), "lr": protocol["head_learning_rate"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=protocol["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=protocol["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    index = b.slice_index(pd.DataFrame({"patient_id": train_ids}), ctx.cache_root)
    loader = make_train_loader(index, ctx.cache_root, protocol, seed, weight_name)

    config = {**task, "seed": seed, "train_ids": train_ids, "validation_ids": ctx.validation_ids,
              "protocol_sha256": ctx.protocol_sha, "source_checkpoint_sha256": b.file_sha256(ctx.source_checkpoint),
              "weight_map": weight_name, "environment": {
                  "python": platform.python_version(), "torch": str(torch.__version__), "device": str(device),
                  "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}}
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    start, best, history = 0, -1.0, []
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(f"{task['run_id']}: saved run has different settings; delete its folder to restart")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, best, history = state["epoch"] + 1, state["best"], state["history"]
        b.restore_rng(state["rng"])
        log(f"{task['run_id']}: resuming at epoch {start + 1}")
    else:
        b.atomic_json(run_dir / "config.json", config)
        if spec["head"]:
            # Step 0, built in: an untrained head must not change the base model.
            base_only = RefinedUNet(protocol["base_channels"], False).to(device)
            base_only.base.load_state_dict(model.base.state_dict())
            check_ids = ctx.validation_ids[:3]
            with_head = quick_validation_dice(model, check_ids, ctx.cache_root, device, protocol["inference_batch_size"])
            without = quick_validation_dice(base_only, check_ids, ctx.cache_root, device, protocol["inference_batch_size"])
            b.atomic_json(run_dir / "epoch0_check.json", {"with_head": with_head, "base_only": without})
            if abs(with_head - without) > 1e-6:
                raise RuntimeError(f"Untrained head changed the output: {with_head} vs {without}")
            b.seed_everything(seed)

    loss_name = spec["loss"]
    for epoch in range(start, protocol["epochs"]):
        loader.sampler.epoch = epoch
        model.train()
        if spec["frozen_base"]:
            model.base.eval()
        started, total, seen = time.perf_counter(), 0.0, 0
        for x, y, w in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
            if loss_name == "pilot_balanced_ce":
                loss = pilot_balanced_loss(logits, y)
            else:
                loss = segmentation_loss(logits, y, w.to(device) if spec["size_weights"] else None)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{task['run_id']}: non-finite loss at epoch {epoch + 1}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], protocol["gradient_clip"])
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(x)
            seen += len(x)
        train_seconds = time.perf_counter() - started
        validation_started = time.perf_counter()
        score = quick_validation_dice(model, ctx.validation_ids, ctx.cache_root, device,
                                      protocol["inference_batch_size"])
        improved = score > best
        best = max(best, score)
        scheduler.step()
        history.append({"epoch": epoch + 1, "loss": total / seen, "validation_macro_dice": score,
                        "train_seconds": train_seconds,
                        "validation_seconds": time.perf_counter() - validation_started})
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "best": best, "history": history, "config": config, "rng": b.rng_state()}
        if improved:
            b.save_checkpoint(best_path, state)
        b.save_checkpoint(last_path, state)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        log(f"{task['run_id']}: epoch {epoch + 1}/{protocol['epochs']}, loss {total / seen:.4f}, "
            f"validation Dice {score:.4f}, best {best:.4f}")

    finalize_run(task, ctx, run_dir, log)


def finalize_run(task, ctx, run_dir, log=print):
    """Best checkpoint -> full validation metrics, plus Experiment C variants."""
    protocol, device = ctx.protocol, ctx.device
    model = ctx.model(task["variant"])
    state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    batch, coverage = protocol["inference_batch_size"], protocol["found_min_coverage"]
    predictions = {pid: predict_volume(model, ctx.cache_root / pid, device, batch) for pid in ctx.validation_ids}
    evaluate_predictions(predictions, ctx.validation_ids, ctx.cache_root, coverage, run_dir / "val")
    save_predictions(predictions, run_dir / "predictions_val")
    tta = {pid: predict_volume(model, ctx.cache_root / pid, device, batch, tta=True) for pid in ctx.validation_ids}
    evaluate_predictions(tta, ctx.validation_ids, ctx.cache_root, coverage, run_dir / "val_tta")
    source = source_predictions(ctx, log)
    fused, filtered = {}, {}
    for pid in ctx.validation_ids:
        spacing = volume_zxy_spacing(ctx.cache_root / pid)
        fused[pid] = fuse_with_source(predictions[pid], source[pid])
        filtered[pid] = remove_distant_islands(predictions[pid], source[pid], spacing, protocol["island_min_mm3"])
    evaluate_predictions(fused, ctx.validation_ids, ctx.cache_root, coverage, run_dir / "val_fusion")
    evaluate_predictions(filtered, ctx.validation_ids, ctx.cache_root, coverage, run_dir / "val_island_filter")
    best_epoch = int(state["epoch"]) + 1
    history = pd.read_csv(run_dir / "history.csv")
    b.atomic_json(run_dir / "result.json", {
        "run_id": task["run_id"], "best_epoch": best_epoch, "best_validation_macro_dice": state["best"],
        "train_minutes": float(history.train_seconds.sum() / 60),
        "validation_minutes": float(history.validation_seconds.sum() / 60),
        "finished": utc_now()})
    (run_dir / "last.pt").unlink(missing_ok=True)  # best.pt is kept; last.pt only served resuming
    (run_dir / "DONE").write_text(utc_now())
    log(f"{task['run_id']}: done (best epoch {best_epoch}, validation Dice {state['best']:.4f})")


# --------------------------------------------------------------------------- tuning, summaries, test
def choose_size_boost(runs_root, protocol):
    scores = {}
    for k in protocol["size_boost_candidates"]:
        path = Path(runs_root) / run_id("size_weight", protocol["tune_budget"], 0, k) / "val" / "summary.json"
        if not path.exists():
            raise FileNotFoundError(f"Tuning run not finished: {path.parent.parent.name}")
        scores[k] = json.loads(path.read_text())["macro_dice"]
    best = max(scores.values())
    chosen = min(k for k, v in scores.items() if v == best)
    return chosen, scores


def collect(runs_roots):
    """One row per (run, evaluation kind) from every finished run folder."""
    rows, patients = [], []
    for root in runs_roots:
        for run_dir in sorted(Path(root).glob("*/")):
            if not (run_dir / "DONE").exists():
                continue
            config = json.loads((run_dir / "config.json").read_text())
            for kind_dir in sorted(run_dir.glob("val*/")):
                summary = json.loads((kind_dir / "summary.json").read_text())
                kind = kind_dir.name.replace("val", "").lstrip("_") or "raw"
                meta = {"run_id": config["run_id"], "variant": config["variant"], "budget": config["budget"],
                        "draw": config["draw"], "boost": config.get("boost"), "purpose": config.get("purpose"),
                        "postprocess": kind}
                rows.append({**meta, **summary})
                per_patient = pd.read_csv(kind_dir / "per_patient.csv")
                per_patient = per_patient.assign(**meta)
                patients.append(per_patient)
    if not rows:
        raise FileNotFoundError("No finished runs found")
    runs = pd.DataFrame(rows).drop_duplicates(["run_id", "postprocess"])
    patients = pd.concat(patients, ignore_index=True).drop_duplicates(["run_id", "postprocess", "patient_id"])
    meta_columns = {"run_id", "variant", "purpose", "postprocess", "patient_id"}
    for frame in (runs, patients):
        for column in frame.columns.difference(list(meta_columns)):
            if frame[column].dtype == object:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return runs, patients


def paired_bootstrap(differences, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    differences = np.asarray(differences, float)
    means = rng.choice(differences, (n, len(differences)), replace=True).mean(1)
    return float(differences.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(runs_roots, out_dir, protocol=None, log=print):
    """Tables and figures for the report, from finished validation runs only."""
    protocol = protocol or load_protocol()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs, patients = collect(runs_roots)
    runs.to_csv(out_dir / "all_runs_validation.csv", index=False)
    raw = runs.loc[runs.postprocess == "raw"]
    k = protocol.get("size_boost")
    keep = raw.loc[raw.boost.isna() | (raw.boost == k)] if k is not None else raw.loc[raw.boost.isna()]
    keep = keep.loc[keep.purpose != "diagnosis"]
    metrics = ["macro_dice", "dice_WT", "dice_TC", "dice_ET", "hd95_WT_finite_mean_mm",
               "small_recall_WT", "small_recall_TC", "small_recall_ET",
               "false_alarm_components_WT_per_patient", "precision_WT", "sensitivity_WT"]
    grouped = keep.groupby(["variant", "budget"])[metrics].agg(["mean", "std", "count"])
    grouped.to_csv(out_dir / "by_variant_and_budget.csv")

    # Annotation savings: smallest budget within 1 Dice point of the all-patient result.
    standard = keep.loc[keep.variant == "standard"].groupby("budget").macro_dice.mean().sort_index()
    savings = {}
    if 57 in standard.index:
        target = standard.loc[57] - 0.01
        enough = [n for n, v in standard.items() if n > 0 and v >= target]
        if enough:
            n = min(enough)
            savings = {"budget_needed": int(n), "full_data_dice": float(standard.loc[57]),
                       "dice_at_budget": float(standard.loc[n]),
                       "annotation_saving_percent": 100.0 * (1 - n / 57)}
    b.atomic_json(out_dir / "annotation_savings.json", {"rule": "smallest budget within 0.01 macro Dice of 57 patients",
                                                       "standard_mean_by_budget": {str(i): float(v) for i, v in standard.items()},
                                                       **savings})

    # Paired comparisons with standard fine-tuning at the same budget (patient means over draws).
    raw_patients = patients.loc[patients.postprocess == "raw"]
    comparisons = []
    for variant in ("size_weight", "head", "head_size"):
        for budget in protocol["budgets_B"]:
            ours = raw_patients.loc[(raw_patients.variant == variant) & (raw_patients.budget == budget)]
            if variant in ("size_weight", "head_size") and k is not None:
                ours = ours.loc[ours.boost == k]
            base = raw_patients.loc[(raw_patients.variant == "standard") & (raw_patients.budget == budget)]
            draws = sorted(set(ours.draw) & set(base.draw))
            if not draws:
                continue
            for metric in ("macro_dice", "small_found_WT", "false_alarm_components_WT"):
                a = ours.loc[ours.draw.isin(draws)].groupby("patient_id")[metric].mean()
                c = base.loc[base.draw.isin(draws)].groupby("patient_id")[metric].mean()
                d = (a - c).dropna()
                if d.empty:
                    continue
                mean, low, high = paired_bootstrap(d.to_numpy())
                comparisons.append({"variant": variant, "budget": budget, "draws": len(draws), "metric": metric,
                                    "mean_difference": mean, "ci95_low": low, "ci95_high": high,
                                    "patients_better": int((d > 0).sum()), "patients_worse": int((d < 0).sum())})
    pd.DataFrame(comparisons).to_csv(out_dir / "paired_vs_standard.csv", index=False)

    # Tumour-size strata: validation patients split into whole-tumour volume terciles.
    volumes = raw_patients.drop_duplicates("patient_id").set_index("patient_id").wt_volume_mm3
    terciles = pd.qcut(volumes.rank(method="first"), 3, labels=["smallest third", "middle third", "largest third"])
    strata = raw_patients.assign(tumour_size=raw_patients.patient_id.map(terciles))
    strata = strata.loc[strata.purpose != "diagnosis"]
    strata.groupby(["variant", "budget", "tumour_size"], observed=True).macro_dice.mean().unstack().to_csv(
        out_dir / "dice_by_tumour_size.csv")

    post = runs.loc[runs.purpose != "diagnosis"].groupby(["variant", "budget", "postprocess"])[
        ["macro_dice", "hd95_WT_finite_mean_mm", "small_recall_WT", "false_alarm_components_WT_per_patient"]].mean()
    post.to_csv(out_dir / "postprocessing.csv")
    plot_curves(keep, out_dir / "label_efficiency_curve.png")
    log(f"Summaries written to {out_dir}")
    return grouped


def plot_curves(frame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"standard": "Standard fine-tuning", "size_weight": "Size-weighted loss",
             "head": "Refinement head", "head_size": "Head + size-weighted loss"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for variant, group in frame.groupby("variant"):
        stats = group.groupby("budget")[["macro_dice", "small_recall_WT"]].agg(["mean", "std"])
        for ax, metric, label in ((axes[0], "macro_dice", "Validation macro Dice"),
                                  (axes[1], "small_recall_WT", "Small whole-tumour regions found")):
            ax.errorbar(stats.index, stats[metric]["mean"], yerr=stats[metric]["std"].fillna(0),
                        marker="o", capsize=3, label=names.get(variant, variant))
            ax.set_xlabel("Labelled African patients")
            ax.set_ylabel(label)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def final_test(run_ids, ctx, runs_roots, out_dir, confirm, log=print):
    """Evaluate chosen runs once on the 19 test patients. Refuses a second time."""
    if confirm != "RUN THE TEST SET ONCE":
        raise PermissionError('Pass confirm="RUN THE TEST SET ONCE" after the method is frozen')
    out_dir = Path(out_dir)
    lock = out_dir / "LOCK.json"
    if lock.exists():
        raise FileExistsError(f"The final test already ran: {json.loads(lock.read_text())}")
    status = b.cache_status(pd.DataFrame({"patient_id": ctx.test_ids}), ctx.cache_root)
    if status["ready"] != len(ctx.test_ids):
        raise FileNotFoundError(f"Prepare the test cache first: {status}")
    out_dir.mkdir(parents=True, exist_ok=True)
    b.atomic_json(lock, {"started": utc_now(), "protocol_sha256": ctx.protocol_sha, "runs": list(run_ids)})
    coverage, batch = ctx.protocol["found_min_coverage"], ctx.protocol["inference_batch_size"]
    rows = []
    for rid in run_ids:
        if rid == "standard_b00":
            model, variant = ctx.model("standard"), "standard"
        else:
            run_dir = next((Path(r) / rid for r in runs_roots if (Path(r) / rid / "DONE").exists()), None)
            if run_dir is None:
                raise FileNotFoundError(f"Finished run not found: {rid}")
            variant = json.loads((run_dir / "config.json").read_text())["variant"]
            model = ctx.model(variant)
            model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
        predictions = {pid: predict_volume(model, ctx.cache_root / pid, ctx.device, batch) for pid in ctx.test_ids}
        _, summary = evaluate_predictions(predictions, ctx.test_ids, ctx.cache_root, coverage, out_dir / rid)
        rows.append({"run_id": rid, **summary})
        log(f"Test: {rid} macro Dice {summary['macro_dice']:.4f}")
    pd.DataFrame(rows).to_csv(out_dir / "test_results.csv", index=False)
    b.atomic_json(lock, {"started": json.loads(lock.read_text())["started"], "finished": utc_now(),
                         "protocol_sha256": ctx.protocol_sha, "runs": list(run_ids)})
    return pd.DataFrame(rows)


def describe_data(cache_root, out_dir):
    """Per-patient tumour volumes with centre and scanner (feedback item 2)."""
    target = read_target()
    rows = []
    for row in target.itertuples(index=False):
        directory = Path(cache_root) / row.patient_id
        if not b.valid_cache(directory):
            continue
        mask = np.load(directory / "mask.npy", mmap_mode="r")
        voxel = float(np.prod(volume_zxy_spacing(directory)))
        rows.append({"patient_id": row.patient_id, "split": row.split, "center": row.center,
                     "scanner": row.scanner, "annotated_subregions": row.annotated_subregions,
                     **{f"{name}_volume_ml": float(np.isin(mask, labels).sum() * voxel / 1000)
                        for name, labels in b.REGIONS.items()}})
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise FileNotFoundError(f"No prepared patients found in {cache_root}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "african_patients.csv", index=False)
    frame.groupby("split")[["WT_volume_ml", "TC_volume_ml", "ET_volume_ml"]].describe().to_csv(
        out_dir / "tumour_volume_by_split.csv")
    return frame
