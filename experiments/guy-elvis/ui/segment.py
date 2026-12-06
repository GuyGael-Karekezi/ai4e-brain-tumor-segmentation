"""Local segmentation API and command line for the two exported U-Nets."""

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baseline_inference import load_baseline, predict_nifti


MODELS = {"2d": "standard_ft_20", "2.5d": "context_25d_ft_20"}
MODALITIES = ("t1n", "t1c", "t2w", "t2f")


def load_model(choice, device="cpu"):
    """Load once and reuse the returned model for subsequent cases."""
    return load_baseline(ROOT / "models" / MODELS[choice], device=device)


def filter_mask(mask, spacing):
    """Apply the validation rule to a complete 3D mask with matching axis spacing.

    Work happens inside the bounding box of the predicted tumour. Every
    component, and the largest one, lies inside that box, and a box is convex,
    so labels, sizes and distances match the full-volume computation exactly
    while the label and distance arrays shrink to the box's size.
    """
    boxes = ndi.find_objects((mask > 0).astype(np.uint8))
    if not boxes or boxes[0] is None:
        return mask.copy()
    box = boxes[0]
    crop = mask[box]
    components, count = ndi.label(crop > 0, structure=np.ones((3, 3, 3), dtype=bool))
    if count <= 1:
        return mask.copy()
    sizes = np.bincount(components.ravel())[1:] * np.prod(spacing)
    largest = int(np.argmax(sizes)) + 1
    distances = ndi.distance_transform_edt(components != largest, sampling=spacing)
    nearest = ndi.minimum(distances, labels=components, index=np.arange(1, count + 1))
    del distances
    remove = (sizes < 3000.0) & (nearest > 20.0)
    remove[largest - 1] = False
    cleaned = mask.copy()
    cleaned[box] = np.where(np.r_[False, remove][components], 0, crop)
    return cleaned


def predict_case(model, files, output_dir, batch_size=4):
    """Predict one patient and return paths to the raw and filtered RAS masks."""
    missing = [key for key in MODALITIES if key not in files]
    if missing:
        raise ValueError("Missing MRI modalities: " + ", ".join(missing))
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    raw_path = folder / "prediction_raw.nii.gz"
    filtered_path = folder / "prediction_filtered.nii.gz"
    if any(Path(files[name]).resolve() in (raw_path.resolve(), filtered_path.resolve()) for name in MODALITIES):
        raise ValueError("Use an output directory that does not overwrite an input file")
    raw = predict_nifti(model, files, raw_path, batch_size=batch_size)
    image = nib.load(raw_path)
    x, y, z = image.header.get_zooms()[:3]
    # Validation labels components in Z,X,Y order, including largest-component ties.
    clean = np.moveaxis(filter_mask(np.moveaxis(raw, -1, 0), (z, x, y)), 0, -1)
    nib.save(nib.Nifti1Image(clean.astype(np.uint8, copy=False), image.affine), filtered_path)
    return {"raw": raw_path, "filtered": filtered_path}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="2.5d")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="Load and verify the selected weights without an MRI")
    for key in MODALITIES:
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("predictions"))
    args = parser.parse_args()
    files = {key: getattr(args, key) for key in MODALITIES}
    if not args.check and not all(files.values()):
        parser.error("provide all four MRI files, or pass --check")
    model, info = load_model(args.model, args.device)
    print(f"Loaded {args.model} model from epoch {info['selected_epoch']}")
    if not args.check:
        for key, path in predict_case(model, files, args.output_dir, args.batch_size).items():
            print(f"{key}: {path}")


if __name__ == "__main__":
    main()

