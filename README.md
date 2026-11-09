# AI4E Brain Tumor Segmentation

Group 11 project for AI for Engineers. We train a model to outline tumor regions in MRI scans and study how well it works on BraTS-Africa glioma patients.

## Current progress

- BraTS-Africa glioma: 95 patients, split into 57 possible training patients, 19 validation patients, and 19 held-out test patients.
- Nested African training groups: 5 patients within the 10-patient group, which is within the 20-patient group.
- BraTS-GLI source collection: 1,251 scans, split into 1,121 training and 130 validation scans with no patient overlap.
- Preprocessing, file checks, and the 2D source cache were completed. The notebook explains each step and its recorded output.
- The source 2D U-Net reached **0.8545 mean Dice** on source validation at epoch 10. On the 19 African validation patients, it reached **0.7607 mean Dice** without African training.
- Fine-tuning with 20 African patients reached **0.7799 mean Dice** on African validation, but its boundary error increased. A size-aware correction experiment performed worse and is recorded as a negative result.
- The African test split is reserved for a final comparison after a method is selected.

These are **validation** results, not test results. Dice measures overlap; higher is better. The notebook explains all MRI and model terms in plain language.

## Where to find things

- `brain_tumor_segmentation_project.ipynb`: main notebook with code, saved outputs, figures, and explanations. Training switches are off by default.
- `data/processed/manifests/`: patient lists and fixed split assignments. Use these same splits for fair comparisons.
- `data/processed/quality_control/`: saved file and geometry checks.
- `results/`: compact CSV tables exported from the notebook's saved validation outputs. See its README for metric definitions and limits.
- `experiments/guy-elvis/`: a separate place for Guy Elvis's baseline and other experiments; see its README before adding files.
- `Report/main.tex` and `Report/references.bib`: report source.

## Data and model files

Raw MRI scans, prepared image arrays, and trained model weights are intentionally excluded from Git. Each collaborator should obtain BraTS-GLI access through their own authorized Synapse account and obtain BraTS-Africa from the official TCIA collection. Put the BraTS-GLI ZIP in `data/` and African glioma patient folders in `data/raw/BraTS-Africa/95_Glioma/`. The notebook builds local caches under `~/AI4E_BraTS_cache/` and stores Colab checkpoints in Google Drive.

Do not regenerate the saved patient splits. The manifest paths are relative to the project root, so each teammate can use their own local project folder. Do not commit access tokens, raw scans, caches, or model weights.
