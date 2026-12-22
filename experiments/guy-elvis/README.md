# Guy Elvis baseline training and results

This directory contains **Elvis Guy Bakunzi's independently run baseline training
contribution**: a source 2D U-Net, standard fine-tuning with 5, 10 and 20 African
patients, complete-volume evaluation, saved experiment records and model-use tools.

**Preprocessing, quality checks, cohort construction and fixed patient partitions
were supplied by the data preparation teammates.** Their work remains in the
[main notebook](../../brain_tumor_segmentation_project.ipynb) and the shared
[data records](../../data/processed). This training directory consumes their
prepared arrays; it does not download, extract or preprocess the dataset.
Inference reuses the agreed image orientation and intensity transform for a new case.

For the presentation UI, download the [2D and 2.5D model bundle](https://drive.google.com/file/d/1xK_zbtIj_PzuC95EQpziOfMspq-3Lc8t/view?usp=drive_link) and follow the [local UI guide](ui/README.md). For the full set of independent experiments, see the [aggregate comparison](results/all_models_comparison.csv).

These experiments are separate from the main notebook's runs. In particular, the
results below include an already evaluated 19-patient **test** cohort. They must
not be combined with the main project's validation-only tables or described as
an untouched test set for subsequent development.

## What is included

```text
experiments/guy-elvis/
  README.md
  baseline.ipynb                  Training and evaluation actions
  results.csv                     One row per method dataset and evaluation split
  figures/                        Aggregate plots with no MRI previews
  scripts/summarize_results.py     Regenerate results.csv and plots
  baseline.py                     U-Net loss sampler metrics and training loop
  baseline_workflow.py             Readable notebook actions using prepared data
  baseline_inference.py            Saved-model loading and MRI prediction
  predict.py                      Command-line prediction and model verification
  install_models.py               Verified installation of the shared model asset
  baseline_settings.json          Paths and training settings
  model_bundle_manifest.json      Model archive version sizes and SHA256 checksums
  requirements.txt                Training and testing dependencies
  requirements-inference.txt      Minimal prediction dependencies
  results/                        Original completed experiment records
  tests/                          Model data-loading metric and resume checks
  models/                         Installed model weights ignored by Git
  outputs/                        New local training runs ignored by Git
```

Raw images, masks, prepared arrays, prediction volumes, access credentials and
training-resume `last.pt` files are not part of this contribution.

## Set up the environment

From the repository root:

```bash
cd experiments/guy-elvis
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name guy-elvis-baseline --display-name "Guy Elvis baseline"
```

macOS or Linux:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name guy-elvis-baseline --display-name "Guy Elvis baseline"
```

Python 3.12 is recommended. Select this kernel when opening `baseline.ipynb`.
For prediction only, install `requirements-inference.txt` instead. CPU inference
works; GPU training requires a compatible NVIDIA driver and PyTorch CUDA build.
The original run used PyTorch 2.5.1, NumPy 2.0.1 and CUDA on an RTX 3050 with
4 GB memory. Full original environment records are in the saved configuration
files. Requirements give minimum compatible versions, rather than a lock file.

In the commands below, `python` means this selected environment's interpreter.
Use `.\.venv\Scripts\python.exe` or `.venv/bin/python` explicitly if the environment
has not been activated.

## Install the trained models

The repository's policy excludes trained weights from Git. The model bundle is
therefore a separate download asset named **brain_tumor_baseline_models_v1.zip**.
It contains four portable exports and four selected `best.pt` weight checkpoints.
The portable copies omit patient identifiers, optimizer state and training-resume
state. Tensor weights are unchanged; original checkpoint hashes are retained in
model metadata for provenance.
It contains no MRI data. Obtain it from the team's shared Drive, or attach it to
a GitHub Release and download it through the repository's Releases page.

After downloading:

```bash
python install_models.py --archive /path/to/brain_tumor_baseline_models_v1.zip
python predict.py --check-model
python predict.py --model source --check-model
```

The installer checks the archive version, every file's checksum and extraction
paths before installing under `models/`. A direct HTTPS download can also be used:

```bash
python install_models.py --url "https://your-direct-download-url"
```

For a private GitHub repository, download the asset in an authenticated browser
and use `--archive`. A Drive folder/share page is not itself a direct ZIP URL.
`model_bundle_manifest.json` records no public URL until the asset is published;
the local archive command works without one. Do not commit the model ZIP.

| Model name | Training | Selected epoch |
|---|---|---:|
| `source` | Source MRI training pool only | 28 |
| `standard_ft_5` | Source checkpoint plus 5 African patients | 5 |
| `standard_ft_10` | Source checkpoint plus 10 African patients | 5 |
| `standard_ft_20` | Source checkpoint plus 20 African patients | 13 |

The default prediction model is `standard_ft_20`, which also had the highest
target validation mean Dice among these four baselines. Model checking and
prediction do not require the complete training datasets or their masks.

## Predict one patient

Provide native T1 (`t1n`), contrast-enhanced T1 (`t1c`), T2 (`t2w`) and T2-FLAIR
(`t2f`) NIfTI files. Inputs must already be aligned and skull stripped, with
shape 240 x 240 x 155 and 1 mm spacing, as in the released BraTS data.
The inference code standardizes orientation to RAS and uses the same nonzero
z-score and precision convention as training. It does not register or skull strip
arbitrary scanner data. No reference segmentation is an inference input.

Run this as one line, replacing the example paths:

```bash
python predict.py --model standard_ft_20 --t1n "/MRI/patient-t1n.nii.gz" --t1c "/MRI/patient-t1c.nii.gz" --t2w "/MRI/patient-t2w.nii.gz" --t2f "/MRI/patient-t2f.nii.gz" --output "predictions/patient-prediction-RAS.nii.gz"
```

Use `--device cuda` for a configured GPU environment, and reduce `--batch-size`
to 2 or 1 if memory is insufficient. The output mask is saved with its RAS affine:

| Label | Region |
|---|---|
| 0 | Background |
| 1 | Necrotic or non-enhancing tumor core |
| 2 | Edema or infiltrated tissue |
| 3 | Enhancing tumor |

For Python use or a refinement head:

```python
from baseline_inference import load_baseline

model, info = load_baseline("models/source", device="cpu")
# batch has shape (batch_size, 4, 240, 240)
# logits, decoder_features = model(batch, return_features=True)
```

## Train using the data team's prepared cache

Do not regenerate the shared patient splits. Edit `baseline_settings.json`:

- `data_project_root`: repository root relative to this directory, normally `../..`.
- `cache_root`: the prepared-cache location. The default `../../data/cache` matches
  Elvis's local experiment. The main preprocessing workflow may instead use
  `~/AI4E_BraTS_cache`; replace it with that computer's actual absolute path.
- `output_root`: new local run directory, normally `outputs/baseline`.
- `run_name`: choose a new name when changing training settings.

The cache contract is:

```text
<cache_root>/processed_2d/source/<patient_id>/
  images.npy      float16  (155, 4, 240, 240)
  mask.npy        uint8    (155, 240, 240)
  metadata.json   RAS affine spacing channel order and preprocessing version
<cache_root>/processed_2d/target/<patient_id>/
  images.npy
  mask.npy
  metadata.json
```

Metadata uses `preprocessing: ras-nonzero-zscore-v1`, modalities in order
`t1n, t1c, t2w, t2f`, a 4 x 4 `ras_affine`, and `spacing_mm: [1, 1, 1]`.
An older array-only cache needs the correct upstream spatial metadata; ask the
data preparation teammate for a compatible cache. Do not substitute an identity
affine. MRI slices become float32 and masks become integer tensors during loading.

Open `baseline.ipynb` from this directory and run the desired action cells.
Each cell imports its helpers and reloads settings. Recommended order: cache
status, slice index, input inspection, tiny overfit check, resource benchmark,
source training, source validation, target transfer, and independent 5/10/20
fine-tuning. The index is persisted and reused if cached files have not changed.

Source training uses 1,121 scans with 130 validation scans, grouped by subject.
Target adaptation uses nested subsets of the 57-patient pool and the same
19 validation patients. Those 19 validation labels are additional to each nominal
training-label budget. All budgets restart from the same source weights.

| Setting | Source | Adaptation |
|---|---:|---:|
| Architecture | 2D U-Net with base width 16 | Same U-Net |
| Input and output channels | 4 and 4 | 4 and 4 |
| Batch size | 4 | 4 |
| Epochs in completed run | 30 | 20 |
| Sampled slices per epoch | 8,192 | 2,048 |
| AdamW initial learning rate | 0.001 | 0.0001 |
| Weight decay | 0.00001 | 0.00001 |
| Training seed | 42 | 42 |

Loss is foreground soft Dice plus four-class cross-entropy. Training uses instance
normalization, cosine learning-rate scheduling, gradient clipping and mixed precision
on CUDA. Sampling is half tumor-positive and half negative slices with replacement;
a sampled epoch is not a full pass over all slices. Augmentation applies paired
flips and 90-degree rotations plus MRI-only intensity scale and shift.

New runs save `best.pt`, `last.pt`, `config.json` and `history.csv` under `outputs/`.
Existing `last.pt` resumes automatically at epoch boundaries with unchanged
settings. Installed shared `best.pt` checkpoints initialize or evaluate selected
models; they do not represent the final optimizer state of an interrupted run.
No long training or cache preparation runs automatically when importing a module.

## Reproduce the follow-up experiments

Run from this directory with the training requirements and the same prepared cache. Train the standard 20-patient control in `baseline.ipynb` first so the follow-up runs can check its complete training configuration. The source checkpoint can be trained locally or installed from the v1 baseline bundle. The two-model UI ZIP contains inference weights and is for prediction.

| Experiment | Entry point |
| --- | --- |
| Size-weighted 2D | `python size_aware_experiment.py train --budget 20`, then repeat with `compare` |
| Three-slice 2.5D | `python train_25d.py run` trains and compares against standard 2D |
| 3D prediction filters | `python validate_postprocessing.py --model context_25d_ft_20` |
| 2.5D small-component oversampling | [`train_25d_oversampling.ipynb`](train_25d_oversampling.ipynb) or `python train_25d_oversampling.py run` |

Run the 2.5D filter comparison before comparing oversampling. To evaluate filters on standard 2D, pass `--model standard_ft_20`. The `run` actions save checkpoints and validation metrics in the configured output directory. Repeat a training action to resume an interrupted run. These follow-up entry points evaluate the African validation partition.

The 2.5D runs start from the same source weights in the centre-slice channels, with zero weights for the neighbouring slice inputs. The oversampler draws 50% tumour-free slices, 25% other positive slices, and 25% slices sampled via small 3D components (up to 1,000 mm³). The fixed volume-and-distance filter removes predicted components smaller than 3,000 mm³ and farther than 20 mm from the largest predicted component. The [local UI guide](ui/README.md) explains model loading and overlay coordinates.

## Recorded results

The [full comparison](results/all_models_comparison.csv) adds the size-weighted 2D run, original and oversampled 2.5D, and the evaluated prediction filters. Each row identifies the dataset split and policy. Blank cells indicate unrecorded metrics.

| 20-patient pipeline | African validation mean Dice | WT HD95 (mm) | Small WT / TC / ET components found |
| --- | ---: | ---: | --- |
| Standard 2D | 0.7998 | 32.74 | 4/14 · 12/17 · 15/20 |
| Size-weighted 2D | 0.7978 | 34.16 | 4/14 · 12/17 · 14/20 |
| Standard 2D + filter | 0.8014 | 24.05 | 4/14 · 12/17 · 15/20 |
| Original 2.5D + filter | 0.8001 | 19.91 | 5/14 · 13/17 · 16/20 |
| Oversampled 2.5D + filter | 0.7969 | 24.09 | 3/14 · 12/17 · 14/20 |

WT, TC, and ET mean whole tumor, tumor core, and enhancing tumor. Lower HD95 is better. Filtered 2.5D is the demo default for the small-region and boundary objectives. Filtered 2D has the highest mean validation Dice. The later models were evaluated on validation only.

[results.csv](results.csv) is the compact experiment index requested for this directory. It includes the dataset, validation/test split, evaluated patients and scans, WT/TC/ET/mean Dice, selected epoch, checkpoint path, seed, and split-manifest fingerprint. Source validation has 130 scans from 114 subjects; its Dice is averaged over scans. African validation and test each contain 19 patients, with separate rows for each model.

These tables describe Elvis's completed run, not a rerun of the main project
notebook. All methods use the same 19 African test patients. WT = labels 1/2/3,
TC = labels 1/3, and ET = label 3. Higher Dice is better.

| Method | WT Dice | TC Dice | ET Dice | Mean Dice |
|---|---:|---:|---:|---:|
| Source only | 0.8369 | 0.6850 | 0.6510 | 0.7243 |
| Fine-tuned on 5 patients | 0.8294 | 0.6591 | 0.7021 | 0.7302 |
| Fine-tuned on 10 patients | 0.8329 | 0.6782 | 0.7018 | 0.7376 |
| Fine-tuned on 20 patients | 0.8578 | 0.6860 | 0.7067 | 0.7502 |

The source checkpoint reached 0.8684 mean Dice on the separate 130-scan source
validation cohort. Target validation mean Dice was 0.7809, 0.7917, 0.7930 and
0.7998 for source only and the 5/10/20-patient models respectively.

Twenty-patient adaptation improved mean test Dice by 2.59 percentage points and
enhancing-tumor Dice by 5.57 points, but improvement was not uniform: 13 patients
improved and 6 worsened. Whole-tumor HD95 worsened from 10.04 to 15.39 mm.
One patient had a complete TC/ET miss for every method. This is a useful baseline,
not evidence that the proposed size-aware refinement has already succeeded.

Metric conventions:

- Predictions are reconstructed into full 3D volumes before evaluation.
- Dice is 1 for both-empty masks and 0 for one-empty masks. Present-only means
  are also recorded. All target test reference regions are present.
- HD95 uses physical spacing and the maximum of the two directed 95th-percentile
  surface distances. One-empty results are infinite; both-empty results are
  undefined. TC and ET finite means each omit one infinite test case, whose
  failure count must be reported alongside the mean.
- Provisional small-component coverage recall uses 26-connected reference
  components <=1,000 mm3 and at least 10% predicted coverage. Small ET recall
  rose from 12/25 to 16/25. This is not one-to-one lesion detection.
- Only one training seed and fixed label-subset selection were evaluated.
  Patient bootstrap intervals do not capture all training or hospital variation.

See [test results](results/test_comparison.csv),
[validation results](results/validation_comparison.csv),
[training summary](results/analysis/training_summary.csv), and
[paired changes](results/analysis/paired_test_changes.csv).
Aggregate summaries, histories and configurations without patient identifiers are
under `results/`. Detailed patient records remain local.
`results/final_protocol.json` fingerprints the original selected checkpoints;
portable model files have their own checksums in `model_bundle_manifest.json`.

## Aggregate figures

![African test Dice across label budgets](figures/test_dice_by_budget.png)

![Source and African validation curves](figures/training_validation_curves.png)

The figures show aggregate results only. Source and target validation appear in separate panels because they use different cohorts. Regenerate the CSV and plots with:

`ash
python scripts/summarize_results.py
`

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests use small temporary arrays and require the repository's shared CSV manifests,
but no raw MRI data. They cover architecture/gradients, paired augmentation,
balanced sampling, metric edge cases, epoch-boundary resume, notebook independence
and model serialization. They do not measure segmentation accuracy; that comes
from the recorded patient evaluations above.

## Scope and future work

Elvis's contribution here includes the 2D baseline, standard adaptation,
size-weighted and 2.5D experiments, evaluation and model handoff. Preprocessing and split
creation are credited to the data preparation teammates and are not reintroduced
as independent work in this directory.

The [completion experiments](../completion/README.md) document the team's broader
label-efficiency and size-aware ablations. Repeat seeds and examine boundary errors
and complete misses to assess the stability of the results. The size-weighted
experiments use reference masks only during training.

The test results have already been examined. Further changes informed by them
are exploratory on this cohort. Confirmatory conclusions require an appropriate
independent evaluation or predeclared resampling procedure.

## Indaba reviewer follow-up

The [Colab notebook](colab_reviewer_followup.ipynb) applies the same 3D
volume-and-distance filter to the original source checkpoint and to six
adapted checkpoints. Sections 1–3 and 10 score the source control.
Section 11 audits the adapted checkpoints. Both splits have 19 patients.
The adapted means average three seeds on the same patients.

| Model | Validation WT HD95, raw → filtered (mm) | Test WT HD95, raw → filtered (mm) |
| --- | ---: | ---: |
| Source only | 27.64 → 17.10 | 10.04 → 10.01 |
| Adapted 2D | 32.48 → 23.80 | 13.36 → 7.62 |
| Adapted 2.5D | 29.22 → 19.61 | 12.42 → 7.23 |

The filtered source checkpoint had the lowest validation mean. Both adapted
models had lower filtered means on test. Filtering reduced the mean number
of false whole-tumor components for every checkpoint on both splits. On test,
removed voxels overlapped the expert whole-tumor mask on 41 voxels for source,
2 for adapted 2D, and 6 for adapted 2.5D. Adapted voxel counts are pooled over
seed–patient evaluations and may count the same patient more than once.

See the [aggregate audit CSV](results/source_and_adapted_summary.csv) for
per-run regional metrics, infinite HD95 counts, false component counts and
expert-mask overlap. The thresholds were reused unchanged. Their original
selection process is undocumented in the records we checked.

## Publishing this contribution

Commit code and aggregate results from this directory on a contributor branch.
`models/`, training outputs and imaging data are ignored. Keep the released
inference bundles in the shared Drive or as separate release assets.

GitHub blocks regular Git files larger than 100 MiB and warns above 50 MiB;
the model bundle should remain a separate asset rather than a repository blob.
See [GitHub's large-file guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).
Repository code and model reuse follow the group's agreed sharing policy; this
contribution does not assign a new license to teammates' code or to the datasets.
