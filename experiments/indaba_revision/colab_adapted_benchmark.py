"""Run after the setup cell of the reviewer follow-up notebook."""

from datetime import datetime, timezone

import pandas as pd


benchmark_seed = 42
benchmark_models = (("standard_ft_20", 0), ("context_25d_ft_20", 1))
review = OUTPUT_ROOT / "reviewer_followup" / "validation" / f"seed_{benchmark_seed}"
if "benchmark_root" not in globals():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    benchmark_root = out / f"adapted_benchmark_seed_{benchmark_seed}_{stamp}"

rows = []
for method, radius in benchmark_models:
    checkpoint = OUTPUT_ROOT / "runs" / f"seed_{benchmark_seed}" / method / "best.pt"
    recorded = json.loads((review / method / "protocol.json").read_text())
    folder = benchmark_root / method
    run_revision(
        "predict_validation.py", "--repo", snapshot, "--raw", RAW_ROOT,
        "--cache", cache, "--checkpoint", checkpoint,
        "--sha256", recorded["checkpoint"], "--radius", radius, "--out", folder,
    )
    protocol = json.loads((folder / "protocol.json").read_text())
    size = json.loads((folder / "model_size.json").read_text())
    timing = pd.read_csv(folder / "efficiency_by_patient.csv").iloc[1:]
    rows.append({
        "model": method,
        "seed": benchmark_seed,
        "gpu": protocol["gpu"],
        "torch_version": protocol["torch_version"],
        "timed_patients": len(timing),
        **size,
        "inference_median_s": timing.inference_seconds.median(),
        "inference_iqr_s": timing.inference_seconds.quantile(.75) - timing.inference_seconds.quantile(.25),
        "filter_helper_median_s": timing.filtering_seconds.median(),
        "peak_allocated_gpu_mib": timing.peak_allocated_gpu_bytes.max() / (1024**2),
    })

benchmark_summary = pd.DataFrame(rows)
summary_path = benchmark_root / "adapted_efficiency_summary.csv"
benchmark_summary.to_csv(summary_path, index=False)
print(benchmark_summary.round(3).to_string(index=False))
print("Share this aggregate file:", summary_path)
