"""Run in the reviewer notebook after Sections 1–3 and revision setup."""

import urllib.request

import numpy as np
import pandas as pd


lesion_root = out / "lesion_followup_test"
lesion_root.mkdir(parents=True, exist_ok=True)
metrics_path = revision_scripts / "brats_2023_metrics.py"
upstream_url = "https://raw.githubusercontent.com/rachitsaluja/BraTS-2023-Metrics/main/metrics.py"
if not metrics_path.is_file():
    with urllib.request.urlopen(upstream_url, timeout=30) as response:
        metrics_path.write_bytes(response.read())
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "connected-components-3d", "surface-distance"], check=True)

patient_ids = sorted(target.loc[target.split.eq("test"), "patient_id"])
assert len(patient_ids) == len(set(patient_ids)) == 19 and not set(patient_ids) & (train_ids | val_ids)
completion.prepare_cache([pid for pid in patient_ids if not b.valid_cache(cache / pid)], RAW_ROOT, cache)
checkpoints = [("original_checkpoint", "source_only", 0, source_local)]
checkpoints += [
    (f"seed_{seed}", method, radius, OUTPUT_ROOT / "runs" / f"seed_{seed}" / method / "best.pt")
    for seed in SEEDS for method, radius in (("standard_ft_20", 0), ("context_25d_ft_20", 1))
]
device = torch.device("cuda")
summaries = []
for run, method, radius, checkpoint in checkpoints:
    recorded = OUTPUT_ROOT / "reviewer_followup" / "test" / run / method / "protocol.json"
    digest = json.loads(recorded.read_text())["checkpoint"]
    if b.file_sha256(checkpoint) != digest:
        raise ValueError(f"Checkpoint does not match the recorded audit: {method} {run}")
    model_dir = lesion_root / run / method
    variant_names = ("volume_and_distance",) if method == "source_only" else ("raw", "volume_and_distance")
    # Store masks on the local runtime. Keep only aggregate and private score CSVs on Drive.
    mask_dirs = {variant: LOCAL_ROOT / "lesion_masks" / digest / variant for variant in variant_names}
    missing_outputs = [variant for variant in variant_names
                       if not (model_dir / variant / "lesion_summary.csv").is_file()]
    if missing_outputs:
        for variant in missing_outputs:
            mask_dirs[variant].mkdir(parents=True, exist_ok=True)
        pending = [pid for pid in patient_ids
                   if any(not (mask_dirs[v] / f"{pid}.npy").is_file() for v in missing_outputs)]
        if pending:
            model = b.UNet2D(base_settings["base_channels"], context_radius=radius).to(device)
            b.load_weights(model, checkpoint)
            for pid in pending:
                raw = b.predict_patient(model, cache / pid, device, base_settings["inference_batch_size"])
                masks = post.filter_predictions(raw, completion.volume_zxy_spacing(cache / pid))
                for variant in missing_outputs:
                    b.atomic_npy(mask_dirs[variant] / f"{pid}.npy", masks[variant])
            del model
        for variant in missing_outputs:
            args = ("--metrics", metrics_path, "--cohort", cohort, "--cache", cache,
                    "--predictions", mask_dirs[variant], "--split", "test", "--out", model_dir / variant)
            if not summaries and variant == missing_outputs[0]:
                run_revision("lesion.py", *args, "--smoke-test")
            print(f"Scoring {run} {method} {variant}", flush=True)
            run_revision("lesion.py", *args)
    for variant in variant_names:
        summary = pd.read_csv(model_dir / variant / "lesion_summary.csv")
        summaries.append(summary.assign(run=run, model=method, variant=variant))

all_scores = pd.concat(summaries, ignore_index=True)
all_scores.to_csv(lesion_root / "lesion_by_seed.csv", index=False)
print("Share:", lesion_root / "lesion_by_seed.csv")
