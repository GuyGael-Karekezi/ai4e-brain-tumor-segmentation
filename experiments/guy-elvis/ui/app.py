"""Local FastAPI server for the Brain Tumour Segmentation UI demonstration."""

from __future__ import annotations

import base64
import io
import os
import re
import secrets
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

import nibabel as nib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from scipy import ndimage as ndi

from segment import MODALITIES, load_model, predict_case

ROOT = Path(__file__).resolve().parent
SAMPLE_CASES_DIR = ROOT / "sample_cases"
UPLOADS_DIR = ROOT / "uploads"
PREDICTIONS_DIR = ROOT / "predictions"
STATIC_DIR = ROOT / "static"

MODEL_CACHE: Dict[str, object] = {}
MODEL_INFO: Dict[str, dict] = {}
VOLUME_CACHE: Dict[str, dict] = {}
STATS_CACHE: Dict[str, dict] = {}
DEVICE = "cpu"
MAX_UPLOAD_BYTES = 128 * 1024 * 1024
# Memory controls for small hosts. One slice per forward pass keeps activation
# memory low on CPU, and only the most recently viewed cases keep display
# volumes in memory. One prediction runs at a time so concurrent requests
# neither double peak memory nor split the CPUs.
PREDICT_BATCH_SIZE = max(1, int(os.environ.get("PREDICT_BATCH_SIZE", "1")))
MAX_CACHED_CASES = max(1, int(os.environ.get("MAX_CACHED_CASES", "2")))
RECENT_CASES: "OrderedDict[str, None]" = OrderedDict()
PREDICT_LOCK = threading.Lock()
DEMO_USERNAME = os.environ.get("DEMO_USERNAME", "")
DEMO_PASSWORD = os.environ.get("DEMO_PASSWORD", "")
if bool(DEMO_USERNAME) != bool(DEMO_PASSWORD):
    raise RuntimeError("Configure both DEMO_USERNAME and DEMO_PASSWORD.")


def _discover_cases() -> list[dict]:
    cases = []
    for source_name, base_dir in (("sample", SAMPLE_CASES_DIR), ("uploaded", UPLOADS_DIR)):
        if not base_dir.exists():
            continue
        for folder in sorted(base_dir.iterdir()):
            if not folder.is_dir():
                continue
            files = _resolve_case_files(folder)
            if files is not None:
                cases.append(
                    {
                        "id": folder.name,
                        "name": folder.name,
                        "source": source_name,
                        "has_25d": (PREDICTIONS_DIR / folder.name / "2.5d" / "prediction_filtered.nii.gz").exists(),
                        "has_2d": (PREDICTIONS_DIR / folder.name / "2d" / "prediction_filtered.nii.gz").exists(),
                    }
                )
    return cases


def _resolve_case_files(folder: Path) -> Optional[Dict[str, Path]]:
    resolved: Dict[str, Path] = {}
    for mod in MODALITIES:
        candidates = list(folder.glob(f"*-{mod}.nii.gz")) + list(folder.glob(f"{mod}.nii.gz")) + list(folder.glob(f"*{mod}*.nii*"))
        if not candidates:
            return None
        resolved[mod] = candidates[0]
    return resolved


def _get_case_files(case_id: str) -> Dict[str, Path]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", case_id):
        raise HTTPException(status_code=400, detail="Invalid case identifier.")
    for base_dir in (SAMPLE_CASES_DIR, UPLOADS_DIR):
        folder = base_dir / case_id
        if folder.is_dir():
            files = _resolve_case_files(folder)
            if files is not None:
                return files
    raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found or incomplete.")


def _touch_case(case_id: str) -> None:
    """Mark a case as recently viewed and drop cached volumes of older cases."""
    RECENT_CASES.pop(case_id, None)
    RECENT_CASES[case_id] = None
    while len(RECENT_CASES) > MAX_CACHED_CASES:
        old_case, _ = RECENT_CASES.popitem(last=False)
        for key in [k for k in VOLUME_CACHE if k.startswith((f"{old_case}:", f"mask:{old_case}:"))]:
            del VOLUME_CACHE[key]


def _load_canonical_mri(case_id: str, modality: str) -> dict:
    _touch_case(case_id)
    cache_key = f"{case_id}:{modality}"
    if cache_key in VOLUME_CACHE:
        return VOLUME_CACHE[cache_key]
    files = _get_case_files(case_id)
    img = nib.as_closest_canonical(nib.load(files[modality]))
    data = np.asarray(img.dataobj, dtype=np.float32)
    nonzero = data[data > 0]
    p1 = float(np.percentile(nonzero, 1)) if nonzero.size else 0.0
    p99 = max(float(np.percentile(nonzero, 99.5)) if nonzero.size else 1.0, p1 + 1e-5)
    del nonzero
    # Cache the windowed 8-bit display volume (9 MB) instead of float32 data
    # (36 MB). Each slice is identical to windowing the float32 slice on request.
    display = (np.clip((data - p1) / (p99 - p1), 0.0, 1.0) * 255.0).astype(np.uint8)
    entry = {
        "display": display,
        "shape": img.shape,
        "affine": img.affine,
        "p1": p1,
        "p99": p99,
    }
    VOLUME_CACHE[cache_key] = entry
    return entry


def _compute_mask_stats(mask_path: Path, mri_shape: tuple, mri_affine: np.ndarray) -> dict:
    mask_img = nib.load(mask_path)
    if mask_img.shape != mri_shape or not np.allclose(mask_img.affine, mri_affine, atol=1e-5):
        raise ValueError("The MRI and mask must share the same grid")
    mask = np.asarray(mask_img.dataobj, dtype=np.uint8)
    zooms = mask_img.header.get_zooms()[:3]
    voxel_vol = float(np.prod(zooms))

    label_1 = int(np.sum(mask == 1))
    label_2 = int(np.sum(mask == 2))
    label_3 = int(np.sum(mask == 3))
    wt_voxels = label_1 + label_2 + label_3
    tc_voxels = label_1 + label_3

    _, comp_count = ndi.label(mask > 0, structure=np.ones((3, 3, 3), dtype=bool))
    slice_counts = [int(np.sum(mask[:, :, z] > 0)) for z in range(mask.shape[2])]
    peak_slice = int(np.argmax(slice_counts)) if any(slice_counts) else mask.shape[2] // 2

    return {
        "voxel_volume_mm3": round(voxel_vol, 3),
        "necrotic_mm3": round(label_1 * voxel_vol, 1),
        "oedema_mm3": round(label_2 * voxel_vol, 1),
        "enhancing_mm3": round(label_3 * voxel_vol, 1),
        "whole_tumour_mm3": round(wt_voxels * voxel_vol, 1),
        "tumour_core_mm3": round(tc_voxels * voxel_vol, 1),
        "components": int(comp_count),
        "slice_counts": slice_counts,
        "peak_slice": peak_slice,
    }


def _encode_gray_png(arr_u8: np.ndarray) -> str:
    img = Image.fromarray(arr_u8, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@asynccontextmanager
async def lifespan(app: FastAPI):
    import torch

    global DEVICE
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    for name in ("2.5d", "2d"):
        model, info = load_model(name, device=DEVICE)
        MODEL_CACHE[name] = model
        MODEL_INFO[name] = info
    yield
    MODEL_CACHE.clear()
    VOLUME_CACHE.clear()


app = FastAPI(title="AI4E Group 11 · Brain Tumour Segmentation UI", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def protect_demo(request, call_next):
    if DEMO_USERNAME and request.url.path != "/api/health":
        scheme, _, encoded = request.headers.get("authorization", "").partition(" ")
        username = password = ""
        try:
            if scheme.lower() == "basic":
                decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
                username, _, password = decoded.partition(":")
        except (ValueError, UnicodeError):
            pass
        user_ok = secrets.compare_digest(username.encode("utf-8"), DEMO_USERNAME.encode("utf-8"))
        password_ok = secrets.compare_digest(password.encode("utf-8"), DEMO_PASSWORD.encode("utf-8"))
        if not (user_ok and password_ok):
            return JSONResponse(
                status_code=401,
                content={"detail": "Authentication required."},
                headers={"WWW-Authenticate": 'Basic realm="NeuroSeg", charset="UTF-8"'},
            )
    return await call_next(request)


def _validate_case_volumes(files: Dict[str, Path]) -> None:
    """Read every volume and check the grid required by model preprocessing."""
    expected_shape = (240, 240, 155)
    reference_affine = None
    reference_modality = None
    for modality in MODALITIES:
        try:
            image = nib.load(files[modality])
            if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
                raise ValueError("Expected a NIfTI image.")
            # Bound dimensions before reorientation can materialize voxel data.
            if len(image.shape) != 3 or sorted(image.shape) != sorted(expected_shape):
                raise ValueError(f"Expected canonical shape {expected_shape}, got {image.shape}.")
            if image.get_data_dtype().kind not in "iuf":
                raise ValueError("MRI voxel data must contain real numbers.")
            if not np.isfinite(image.affine).all() or np.linalg.matrix_rank(image.affine[:3, :3]) != 3:
                raise ValueError("The spatial affine must be finite and invertible.")
            image = nib.as_closest_canonical(image)
            if image.shape != expected_shape:
                raise ValueError(f"Expected canonical shape {expected_shape}, got {image.shape}.")
            spacing = image.header.get_zooms()[:3]
            if not np.isfinite(spacing).all() or not np.allclose(spacing, (1, 1, 1)):
                raise ValueError(f"Expected 1 mm voxel spacing, got {spacing}.")
            if reference_affine is None:
                reference_affine = image.affine.copy()
                reference_modality = modality
            elif not np.allclose(image.affine, reference_affine, atol=1e-5):
                raise ValueError(f"Canonical grid does not match {reference_modality}; all four MRIs must be aligned.")
            # Reading all voxels catches truncated/compressed payload errors that
            # a valid header alone cannot reveal. Match inference's value checks.
            volume = image.get_fdata(dtype=np.float32, caching="unchanged")
            values = volume[volume != 0]
            if not np.isfinite(volume).all() or not values.size or values.std() < 1e-6:
                raise ValueError("MRI values must be finite with nonconstant, nonzero foreground.")
        except MemoryError:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid {modality} MRI: {exc}") from exc


class PredictRequest(BaseModel):
    case_id: str
    model: str = "2.5d"
    force: bool = False


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "models": {
            k: {
                "selected_epoch": v.get("selected_epoch"),
                "context_radius": v.get("context_radius", 0),
                "base_channels": v.get("base_channels"),
            }
            for k, v in MODEL_INFO.items()
        },
    }


@app.get("/api/cases")
def list_cases():
    return {"cases": _discover_cases()}


@app.post("/api/upload")
async def upload_case(
    case_name: str = Form(...),
    t1n: UploadFile = File(...),
    t1c: UploadFile = File(...),
    t2w: UploadFile = File(...),
    t2f: UploadFile = File(...),
):
    label = re.sub(r"[^A-Za-z0-9_-]", "_", case_name.strip()).strip("-_")[:50] or "case"
    safe_name = f"{label}-{uuid.uuid4().hex[:12]}"
    target_dir = UPLOADS_DIR / safe_name
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    uploads = {"t1n": t1n, "t1c": t1c, "t2w": t2w, "t2f": t2f}
    # Stage outside the case directory so discovery and prediction cannot see
    # a partially written or unvalidated case. Failed uploads are cleaned up.
    with tempfile.TemporaryDirectory(prefix=".ijulu-upload-", dir=UPLOADS_DIR.parent) as directory:
        staging_dir = Path(directory)
        files = {}
        for mod, upload in uploads.items():
            filename = (upload.filename or "").lower()
            if not filename.endswith((".nii", ".nii.gz")):
                raise HTTPException(status_code=400, detail="Upload NIfTI files ending in .nii or .nii.gz.")
            suffix = ".nii.gz" if filename.endswith(".nii.gz") else ".nii"
            dest = staging_dir / f"{safe_name}-{mod}{suffix}"
            total = 0
            with dest.open("wb") as destination:
                while chunk := await upload.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Each MRI file must be at most 128 MiB.")
                    destination.write(chunk)
            if total == 0:
                raise HTTPException(status_code=400, detail="MRI files must not be empty.")
            files[mod] = dest
        _validate_case_volumes(files)
        if (target_dir.resolve().parent != UPLOADS_DIR.resolve()
                or staging_dir.resolve().parent != UPLOADS_DIR.parent.resolve()):
            raise RuntimeError("Upload staging path is outside the expected directory.")
        staging_dir.rename(target_dir)
    return {"case_id": safe_name}


@app.post("/api/predict")
def run_prediction(req: PredictRequest):
    if req.model not in MODEL_CACHE:
        raise HTTPException(status_code=400, detail="Model must be '2.5d' or '2d'.")
    files = _get_case_files(req.case_id)
    out_dir = PREDICTIONS_DIR / req.case_id / req.model
    raw_path = out_dir / "prediction_raw.nii.gz"
    filtered_path = out_dir / "prediction_filtered.nii.gz"
    stats_key = f"{req.case_id}:{req.model}"

    t0 = time.perf_counter()
    with PREDICT_LOCK:
        # Checked under the lock so a request that waited for an identical
        # prediction reuses its output instead of running the model again.
        cached = raw_path.exists() and filtered_path.exists() and not req.force
        if not cached:
            paths = predict_case(MODEL_CACHE[req.model], files, out_dir, batch_size=PREDICT_BATCH_SIZE)
            raw_path, filtered_path = paths["raw"], paths["filtered"]
            # Both files were replaced successfully. The next slice must load the
            # new raw/filtered masks, including when missing outputs were regenerated.
            for mode in ("raw", "filtered"):
                VOLUME_CACHE.pop(f"mask:{req.case_id}:{req.model}:{mode}", None)
            STATS_CACHE.pop(stats_key, None)
    elapsed = round(time.perf_counter() - t0, 2)

    mri = _load_canonical_mri(req.case_id, "t2f")
    if req.force or stats_key not in STATS_CACHE:
        raw_stats = _compute_mask_stats(raw_path, mri["shape"], mri["affine"])
        filt_stats = _compute_mask_stats(filtered_path, mri["shape"], mri["affine"])
        STATS_CACHE[stats_key] = {
            "raw": raw_stats,
            "filtered": filt_stats,
            "removed_components": max(0, raw_stats["components"] - filt_stats["components"]),
            "removed_volume_mm3": round(max(0.0, raw_stats["whole_tumour_mm3"] - filt_stats["whole_tumour_mm3"]), 1),
        }

    return {
        "case_id": req.case_id,
        "model": req.model,
        "cached": cached,
        "elapsed_s": elapsed,
        "shape": list(mri["shape"]),
        "selected_epoch": MODEL_INFO[req.model].get("selected_epoch"),
        "stats": STATS_CACHE[stats_key],
    }


@app.get("/api/slice/{case_id}")
def get_slice(
    case_id: str,
    z: int = 77,
    modality: str = "t2f",
    model: str = "2.5d",
    mask_mode: str = "filtered",
):
    if modality not in MODALITIES:
        raise HTTPException(status_code=400, detail="Invalid modality")
    if model not in ("2.5d", "2d"):
        raise HTTPException(status_code=400, detail="Invalid model")
    if mask_mode not in ("filtered", "raw"):
        raise HTTPException(status_code=400, detail="Invalid mask_mode")

    mri = _load_canonical_mri(case_id, modality)
    depth = mri["shape"][2]
    z = max(0, min(depth - 1, z))

    # Extract axial slice and apply identical RAS display transform (rot90 so anterior is up)
    mri_u8 = np.rot90(mri["display"][:, :, z])

    mask_path = PREDICTIONS_DIR / case_id / model / f"prediction_{mask_mode}.nii.gz"
    mask_b64 = None
    if mask_path.exists():
        mask_cache_key = f"mask:{case_id}:{model}:{mask_mode}"
        if mask_cache_key not in VOLUME_CACHE:
            mask_img = nib.load(mask_path)
            if mask_img.shape != mri["shape"] or not np.allclose(mask_img.affine, mri["affine"], atol=1e-5):
                raise HTTPException(status_code=500, detail="The MRI and mask must share the same grid")
            VOLUME_CACHE[mask_cache_key] = np.asarray(mask_img.dataobj, dtype=np.uint8)
        mask_vol = VOLUME_CACHE[mask_cache_key]
        mask_slice = np.rot90(mask_vol[:, :, z])
        mask_b64 = _encode_gray_png(mask_slice)

    return JSONResponse(
        {
            "case_id": case_id,
            "z": z,
            "depth": depth,
            "modality": modality,
            "model": model,
            "mask_mode": mask_mode,
            "mri_png": _encode_gray_png(mri_u8),
            "mask_png": mask_b64,
        }
    )
