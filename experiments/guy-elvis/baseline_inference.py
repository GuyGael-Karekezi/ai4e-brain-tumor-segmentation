"""Load an exported baseline and predict from four MRI files without a mask.

This file is copied into each portable model export as inference.py.
Only PyTorch, NumPy, and NiBabel are needed for inference.
"""
from pathlib import Path
import hashlib
import importlib.util
import json

import numpy as np
import torch


def load_baseline(model_folder, device="cpu"):
    """Return (model, model_info) using the architecture bundled with its weights."""
    folder = Path(model_folder)
    info = json.loads((folder / "model_info.json").read_text(encoding="utf-8"))
    weights_path = folder / "weights.pt"
    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if digest != info["weights_sha256"]:
        raise ValueError("Saved weights do not match model_info.json")
    architecture_path = folder / "model.py"
    architecture_digest = hashlib.sha256(architecture_path.read_bytes()).hexdigest()
    if architecture_digest != info["architecture_sha256"]:
        raise ValueError("Saved architecture does not match model_info.json")
    specification = importlib.util.spec_from_file_location("exported_unet", architecture_path)
    architecture = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(architecture)
    options = {"context_radius": info["context_radius"]} if info.get("context_radius") else {}
    model = architecture.UNet2D(base_channels=info["base_channels"], **options)
    if options:
        model.prepare_slice_batch = architecture.slice_batch
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.to(torch.device(device)).eval()
    return model, info


def preprocess_mri(file_paths):
    """Use the training normalization on four aligned released BraTS MRI volumes.

    Returns a float16 (C, X, Y, Z) array. Cache-based validation used float16
    inputs, so each channel is normalized in float32 and stored directly in
    float16 with the same rounding as before. Keeping a single float16 copy
    instead of stacked float32 copies cuts peak memory from about 360 MB to
    about 150 MB, which matters on small hosting instances.
    """
    import nibabel as nib
    modalities = ("t1n", "t1c", "t2w", "t2f")
    images = None
    reference_shape, affine = None, None
    for index, modality in enumerate(modalities):
        image = nib.as_closest_canonical(nib.load(file_paths[modality]))
        if reference_shape is None:
            reference_shape, affine = image.shape, image.affine
        if image.shape != reference_shape or not np.allclose(image.affine, affine, atol=1e-5):
            raise ValueError("All four MRI modalities must be spatially aligned")
        if image.shape != (240, 240, 155) or not np.allclose(image.header.get_zooms()[:3], (1, 1, 1)):
            raise ValueError("Use aligned, skull-stripped 240x240x155 BraTS images at 1 mm spacing")
        volume = image.get_fdata(dtype=np.float32, caching="unchanged")
        del image
        foreground = volume != 0
        values = volume[foreground]
        if not np.isfinite(volume).all() or not values.size or values.std() < 1e-6:
            raise ValueError(f"Invalid MRI values: {modality}")
        del volume
        if images is None:
            images = np.zeros((len(modalities), *reference_shape), dtype=np.float16)
        channel = images[index]
        channel[foreground] = (values - values.mean()) / values.std()
        del foreground, values
        if not np.isfinite(channel).all():
            raise ValueError("float16 conversion produced invalid MRI values")
    return images, affine


@torch.inference_mode()
def predict_nifti(model, file_paths, output_path, batch_size=4):
    """Save a uint8 RAS prediction; file_paths needs MRI paths only, never seg."""
    import nibabel as nib
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    images, affine = preprocess_mri(file_paths)
    slices = np.moveaxis(images, -1, 0)
    prediction = np.empty((len(slices), *slices.shape[2:]), dtype=np.uint8)
    device = next(model.parameters()).device
    model.eval()
    for start in range(0, len(slices), batch_size):
        if getattr(model, "context_radius", 0):
            inputs = model.prepare_slice_batch(slices, start, start + batch_size, model.context_radius)
        else:
            inputs = slices[start:start + batch_size]
        # Only the current batch is widened from float16 storage to float32.
        batch = torch.from_numpy(np.ascontiguousarray(inputs, dtype=np.float32)).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(batch)
        prediction[start:start + len(batch)] = logits.argmax(1).cpu().numpy().astype(np.uint8)
    prediction_xyz = np.moveaxis(prediction, 0, -1)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(prediction_xyz, affine), output_path)
    return prediction_xyz
