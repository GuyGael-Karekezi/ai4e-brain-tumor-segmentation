"""Fine-tune a three-slice U-Net and compare it with the saved 2D control."""

import argparse

import pandas as pd
import torch

import baseline as b
from baseline_workflow import Project


BUDGET = 20
METHOD = "context_25d_ft_20"
FIRST_CONV = "encoders.0.layers.0.weight"


def initialize_from_2d(model, source):
    """Put the 2D weights in the center channels and zero the neighbor channels."""
    weights = torch.load(source, map_location="cpu", weights_only=True)["model"]
    expanded = weights[FIRST_CONV].new_zeros(model.state_dict()[FIRST_CONV].shape)
    expanded[:, 4:8] = weights[FIRST_CONV]
    weights[FIRST_CONV] = expanded
    model.load_state_dict(weights)


def run_experiment(action, project_root=None):
    project = Project.open(project_root)
    train, validation = project.budgets[BUDGET], project.target_validation
    control = project.run / "standard_ft_20/best.pt"
    folder = project.run / METHOD
    if action == "check":
        print("Device:", project.device)
        for name, frame in (("Training", train), ("Validation", validation)):
            print(f"{name} cache: {b.cache_status(frame, project.target_cache)['ready']}/{len(frame)}")
        try:
            print("Source checkpoint:", project._checkpoint("source"))
        except FileNotFoundError:
            print("Source checkpoint: missing")
        for path in (control, folder / "last.pt"):
            print(f"{'Ready' if path.is_file() else 'Missing'}: {path}")
        return

    source = project._checkpoint("source")
    project._require_cache(validation, project.target_cache)
    config = project._config("standard_ft_20", train, validation, source)
    saved = torch.load(control, map_location="cpu", weights_only=True)["config"]
    mismatched = sorted(key for key in saved.keys() | config.keys()
                        if saved.get(key) != config.get(key) and key != "environment")
    if mismatched:
        raise ValueError("Settings differ from the saved 2D control: " + ", ".join(mismatched))
    config.update(stage=METHOD, context_radius=1, input_slice_order=[-1, 0, 1],
                  source_initialization="copy center channels, zero neighbor channels")
    model = b.UNet2D(config["base_channels"], context_radius=1)

    if action == "train":
        project._require_cache(train, project.target_cache)
        index = b.slice_index(train, project.target_cache)
        loader = b.make_loader(index, project.target_cache, config["batch_size"],
                               config["samples_per_epoch"], config["seed"], context_radius=1)
        resume = (folder / "last.pt").is_file()
        if not resume:
            initialize_from_2d(model, source)
        try:
            history = b.fit(model, loader, validation, project.target_cache, project.device,
                            folder, config, resume=resume)
        finally:
            loader.dataset.open_arrays.clear()
        project.export_model(METHOD)
        return history

    if action != "compare":
        raise ValueError("Choose check, train, or compare")
    rows = []
    for name, network, path in (("standard_ft_20", project._model(), control),
                                (METHOD, model.to(project.device), folder / "best.pt")):
        checkpoint = b.load_weights(network, path)
        _, summary = b.evaluate(
            network, validation, project.target_cache, project.device,
            batch_size=config["inference_batch_size"], detailed=True,
            output_dir=folder / "comparison" / name,
            small_max_mm3=project.settings["small_max_mm3"],
            small_coverage=project.settings["small_min_coverage"], count_false_components=True,
        )
        rows.append({"method": name, "selected_epoch": checkpoint["epoch"] + 1, **summary})
        print(f"Evaluated {name}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "comparison/validation_comparison.csv", index=False)
    columns = ["method", "selected_epoch", "macro_dice", "hd95_WT_finite_mean_mm",
               "hd95_WT_infinite_n", "false_components_WT_per_patient", "small_recall_WT",
               "small_recall_TC", "small_recall_ET"]
    print(table[columns].round(4).to_string(index=False), flush=True)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "compare", "run"))
    args = parser.parse_args()
    if args.action == "run":
        run_experiment("train")
        run_experiment("compare")
    else:
        run_experiment(args.action)
