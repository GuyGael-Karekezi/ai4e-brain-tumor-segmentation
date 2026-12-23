"""Cache verified validation predictions and benchmark existing checkpoints."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

import baseline as b
import completion
import validate_postprocessing as post


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--radius", type=int, choices=(0, 1), default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if b.file_sha256(args.checkpoint) != args.sha256:
        raise ValueError("Checkpoint digest differs from the recorded protocol")
    _, target, _ = b.read_cohorts(args.repo)
    ids = sorted(target.loc[target.split.eq("validation"), "patient_id"])
    settings = json.loads((args.repo / "experiments/guy-elvis/baseline_settings.json").read_text())
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = dict(checkpoint=args.sha256, radius=args.radius, patients=ids, device=str(device),
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                torch_version=str(torch.__version__), preprocessing=b.PREPROCESS_VERSION)
    protocol = args.out / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != plan:
        raise ValueError("Output directory has another protocol; set a new --out")
    b.atomic_json(protocol, plan)
    model = b.UNet2D(settings["base_channels"], context_radius=args.radius).to(device)
    b.load_weights(model, args.checkpoint)
    pending = [patient for patient in ids if not (args.out / f"{patient}.json").exists()
               or not (args.out / f"{patient}.npy").exists()]
    completion.prepare_cache(pending, args.raw, args.cache)
    for patient in pending:
        folder = args.cache / patient
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        prediction = b.predict_patient(model, folder, device, settings["inference_batch_size"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference = perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        spacing = completion.volume_zxy_spacing(folder)
        start = perf_counter()
        post.filter_predictions(prediction, spacing)
        filtering = perf_counter() - start
        b.atomic_npy(args.out / f"{patient}.npy", prediction)
        b.atomic_json(args.out / f"{patient}.json", dict(
            patient_id=patient, inference_seconds=inference, filtering_seconds=filtering,
            peak_allocated_gpu_bytes=peak))
        print(f"Validation masks {ids.index(patient) + 1}/19", flush=True)
    observations = pd.DataFrame([json.loads((args.out / f"{patient}.json").read_text())
                                 for patient in ids])
    observations.to_csv(args.out / "efficiency_by_patient.csv", index=False)
    b.atomic_json(args.out / "model_size.json", dict(
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        checkpoint_bytes=args.checkpoint.stat().st_size))


if __name__ == "__main__":
    main()
