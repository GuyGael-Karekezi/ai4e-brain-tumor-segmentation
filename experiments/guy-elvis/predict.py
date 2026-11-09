"""Run a saved baseline on another computer without the training datasets.

Examples:
    python predict.py --check-model
    python predict.py --model source --check-model
    python predict.py --t1n T1.nii.gz --t1c T1c.nii.gz --t2w T2.nii.gz --t2f FLAIR.nii.gz
"""
from pathlib import Path
import argparse
import json

import torch
from baseline_inference import load_baseline, predict_nifti


def main():
    parser = argparse.ArgumentParser(description="Load a saved brain tumor baseline or predict one MRI case.")
    parser.add_argument("--model", default="standard_ft_20",
                        choices=["source", "standard_ft_5", "standard_ft_10", "standard_ft_20"])
    parser.add_argument("--model-dir", type=Path, help="Use a custom extracted export folder instead.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--check-model", action="store_true", help="Load and verify the model; no MRI files needed.")
    for modality in ("t1n", "t1c", "t2w", "t2f"):
        parser.add_argument("--" + modality, type=Path)
    parser.add_argument("--output", type=Path, default=Path("predictions/prediction-RAS.nii.gz"))
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment. Use --device cpu.")
    root = Path(__file__).resolve().parent
    if args.model_dir:
        folder = args.model_dir.resolve()
    else:
        settings = json.loads((root / "baseline_settings.json").read_text(encoding="utf-8"))
        output_root = Path(settings["output_root"])
        if not output_root.is_absolute():
            output_root = root / output_root
        folder = root / 'models' / args.model
        if not (folder / 'model_info.json').exists():
            folder = output_root / settings["run_name"] / "exports" / args.model
    if not (folder / "model_info.json").exists():
        parser.error(f"Model export not found: {folder}. Run install_models.py with the shared model archive first.")
    model, info = load_baseline(folder, device=args.device)
    print("Loaded model:", info["method"])
    print("Selected epoch:", info["selected_epoch"])
    print("Device:", args.device)
    print("Model folder:", folder)
    if args.check_model:
        print("Model and weight checks passed. No MRI files were read.")
        return
    paths = {name: getattr(args, name) for name in ("t1n", "t1c", "t2w", "t2f")}
    missing = ["--" + name for name, path in paths.items() if path is None]
    if missing:
        parser.error("Provide all four MRI modalities: " + " ".join(missing))
    for name, path in paths.items():
        if not path.is_file():
            parser.error(f"MRI file not found for {name}: {path}")
    prediction = predict_nifti(model, paths, args.output, batch_size=args.batch_size)
    print("Saved prediction:", args.output.resolve())
    print("Prediction shape:", prediction.shape)
    print("Labels: 0 background, 1 core, 2 edema/infiltrated tissue, 3 enhancing tumor")


if __name__ == "__main__":
    main()
