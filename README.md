# AI4E Brain Tumor Segmentation

Group 11 project for AI for Engineers: source training on BraTS 2023 Adult Glioma, followed by label-efficient adaptation and evaluation on BraTS-Africa glioma MRI.

## Current progress

- BraTS-Africa glioma cohort: 95 patients, fixed 57 adaptation / 19 validation / 19 test split.
- Nested adaptation budgets: 5, 10, and 20 labeled patients.
- BraTS-GLI source: 1,251 scans, with a subject-level 1,121 training / 130 validation split.
- Source geometry and segmentation labels validated; local 2D preprocessing cache completed.
- Next: build a 2D U-Net training pipeline with saved checkpoints.

## Files

- `brain_tumor_segmentation_project.ipynb`: main project notebook.
- `data/processed/manifests/`: saved patient inventories and split assignments.
- `data/processed/quality_control/`: validation summaries.
- `Report/main.tex` and `Report/references.bib`: proposal source.

## Data setup

MRI data and local caches are intentionally excluded from Git. Each collaborator should obtain BraTS-GLI access through their own authorized Synapse account and download BraTS-Africa from its official TCIA collection. Place the BraTS-GLI ZIP in `data/` and BraTS-Africa glioma patient folders in `data/raw/BraTS-Africa/95_Glioma/`. The notebook's resumable cache cells build `~/AI4E_BraTS_cache/` locally.

Run the notebook from the project root. The saved manifests fix patient assignments for reproducible experiments. Do not regenerate splits during model training.
