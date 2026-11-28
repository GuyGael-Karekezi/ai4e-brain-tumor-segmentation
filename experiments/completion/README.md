# Completion experiments

This folder runs everything still needed for the final report, on top of Elvis's baseline code in `experiments/guy-elvis/`. Same U-Net, preprocessing, sampling, augmentation and training settings, so standard fine-tuning in draw 0 repeats his runs.

| Experiment | Question | Runs |
|---|---|---|
| A. Label-efficiency curve | How much expert annotation does few-label adaptation save? | Standard fine-tuning at 5, 10, 20, 40, 57 African patients x 3 nested draws, plus the source model (0 patients) |
| B. Size-aware ablation | Does size-aware training find more small regions without adding false alarms? | Size-weighted loss, refinement head, and both, at 5, 10, 20 patients x 3 draws, against standard fine-tuning on the same patients |
| C. Post-processing | Do cheap fixes reduce false alarms? | Flip test-time augmentation, source-outline fusion, distant-island filter, on every run's validation predictions (no training) |
| Diagnosis | Did the midterm pilot's loss cause its over-prediction? | One run of the pilot's 50/50 balanced loss on a frozen U-Net |

`protocol.json` (all settings) and `draws.csv` (which patients form each budget) were frozen on 2026-11-28 before any new run. Only `size_boost` is filled in later, from the two tuning runs. Test patients are read only by `final-test`, which refuses to run twice.

## Label-efficiency experiments (Experiment A) on Colab Pro

Use `colab_label_efficiency.ipynb`. It runs the 16 Experiment A runs in one Colab account: about 3 hours on an L4 GPU or 5 on a T4.

1. In Google Drive, create `MyDrive/AI4E_completion/` containing:
   - `95_Glioma/`: the 95 patient folders from Box `project/data/raw/BraTS-Africa/95_Glioma/`;
   - `best.pt`: the **source** model from `models/source/` in Elvis's `brain_tumor_baseline_models_v1.zip`, at the top of the folder or in `source/`. The notebook checks its SHA-256 against `experiments/guy-elvis/model_bundle_manifest.json` and stops if it is a fine-tuned model or an unknown file;
2. Open the notebook in Colab (**File → Upload notebook**). Choose **Runtime → Change runtime type → L4 GPU** (or T4), then **Runtime → Run all**.
3. If Colab disconnects, reconnect and **Run all** again. Finished runs are skipped; an interrupted run resumes from its last epoch.
4. The last cell writes the report tables, `annotation_savings.json` and `label_efficiency_curve.png` to `MyDrive/AI4E_completion/results/`. The `describe-data` table (tumour volume, centre and scanner per patient) goes to `results/data/`.

Your 5-, 10- and 20-patient runs are the standard fine-tuning baseline for the size-aware experiments. Share `draws.csv` and the `runs/standard_b05_*`, `standard_b10_*`, `standard_b20_*` folders with the teammates running Experiment B, so they compare on the same patients instead of retraining them.

## Size-aware experiments (Experiment B) on Colab Pro

Use `colab_size_aware.ipynb` in the same Drive folder, after the Experiment A runs have finished. The repository is private, so put the project code in the Drive folder as `ai4e_repo_for_drive.zip` (the repository folder zipped without `.git`); the notebook unpacks it. It runs the size-weighted, refinement-head and combined variants at 5, 10 and 20 patients (3 draws each) plus the pilot-loss diagnosis: about 6 hours on an L4 GPU.

1. **Runtime → Change runtime type → L4 GPU**, then **Runtime → Run all**. The notebook checks that the 9 standard runs at 5, 10 and 20 patients are in `runs/`.
2. Stage 1 (12 runs) trains the two tuning runs, the refinement-head runs and the diagnosis run. The notebook then picks the size-weight strength with `choose-boost` and records it in `results_size_aware/chosen_size_boost.json`. Stage 2 (17 runs) trains the size-weighted and combined runs with that strength.
3. If Colab disconnects, reconnect and **Run all** again. Finished runs are skipped, and the strength is chosen again from the same tuning runs.
4. The last cell writes the paired comparisons with standard fine-tuning, Dice by tumour size and the curves to `MyDrive/AI4E_completion/results_size_aware/`, leaving `results/` unchanged.

Record the chosen strength in `protocol.json` afterwards with `python run.py choose-boost --runs-root <runs folder> --write`, and commit it.

## Whole plan across several Kaggle accounts

The rest of this file runs Experiments A and B together, split over five Kaggle accounts with `kaggle_runner.ipynb`.

### What you need

1. **The BraTS-Africa glioma scans**: the 95 patient folders (`BraTS-SSA-xxxxx-000/` with `-t1n`, `-t1c`, `-t2w`, `-t2f`, `-seg` `.nii.gz` files). They are in the team Box at `project/data/raw/BraTS-Africa/95_Glioma/`, or download them from [TCIA](https://www.cancerimagingarchive.net/collection/brats-africa/) (CC BY 4.0).
2. **Elvis's trained source model**: `models/source/best.pt` inside `brain_tumor_baseline_models_v1.zip` on the team's shared drive. Every run starts from it, so the BraTS-GLI source scans are **not** needed.
3. **A Kaggle account per person** with phone verification (needed for GPUs and internet). Each account gets about 30 GPU-hours a week.

### One-time setup (one person)

1. Make a folder with the 95 patient folders and a `source/` folder containing `best.pt`. Zip it.
2. On Kaggle: **Datasets → New Dataset**, upload the zip, keep it **Private**, name it e.g. `ai4e-africa-glioma`.
3. Dataset page → **Settings → Sharing**: add each teammate's Kaggle username.

### Stage 1 (everyone, in parallel)

27 runs split over 5 accounts, about 2 hours each.

1. Kaggle: **Create → New Notebook → File → Import Notebook**, upload `kaggle_runner.ipynb` from this folder.
2. Right panel: Accelerator **GPU T4 x1**, Internet **on**, **Add Input** → the team dataset.
3. In the first code cell set `STAGE = 1` and your `SHARD` (0 to 4, one per person). Leave `OF = 5`.
4. **Save Version → Save & Run All (Commit)**. It keeps running if you close the tab.
5. When it finishes: open the version → **Output** → download `runs_stage1_shard<K>.zip` → upload it to Box `project/results/completion/`.

If a session stops early, run the same shard again: finished runs are skipped and an interrupted run resumes from its last epoch.

### Between the stages (one person, on a laptop)

```bash
cd experiments/completion
python run.py choose-boost --runs-root <folder with the unzipped stage 1 runs> --write
git commit -am "Record size-weight strength from tuning runs" && git push
```

### Stage 2 (everyone)

Same steps with `STAGE = 2`: 17 runs, about 1.5 hours per account.

## Results (laptop, no GPU needed)

```bash
python run.py summarize --runs-root <unzipped runs folders...> --out ../../results/completion
python run.py describe-data --cache-root <cache folder> --out ../../results/completion/data
```

This writes:
- `by_variant_and_budget.csv`: mean and SD over draws.
- `paired_vs_standard.csv`: bootstrap 95% CIs and patients better/worse.
- `annotation_savings.json`: the smallest budget within 0.01 Dice of all 57 patients.
- `dice_by_tumour_size.csv`, `postprocessing.csv`.
- `label_efficiency_curve.png`.

## Final test (once, after the method is chosen on validation)

In one Kaggle session with the dataset and all run folders attached:

```bash
python run.py cache --raw-root <raw> --cache-root <cache> --include-test
python run.py final-test --runs standard_b00 standard_b20_d0 <chosen runs...> \
  --runs-root <runs folders...> --cache-root <cache> --source <best.pt> \
  --out <output>/final_test --confirm "RUN THE TEST SET ONCE"
```

Elvis already evaluated the four baselines on the test set, so report those numbers as previously seen.

## Checks

```bash
python -m unittest discover -s tests -v
```

The tests use synthetic scans. They cover cache building, the loss (identical to Elvis's when weights are 1), weight maps, the zero-start refinement head, metrics, post-processing, both stages end to end, resuming, and the test-set lock.
