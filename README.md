# AI4E Brain Tumor Segmentation

Group 11 project for AI for Engineers. We train a model to outline tumor regions in MRI scans and study how well it works on BraTS-Africa glioma patients.

## Current progress

- BraTS-Africa glioma: 95 patients, split into 57 possible training patients, 19 validation patients, and 19 held-out test patients.
- Nested African training groups: 5 patients within the 10-patient group, which is within the 20-patient group.
- BraTS-GLI source collection: 1,251 scans, split into 1,121 training and 130 validation scans with no patient overlap.
- Preprocessing, file checks, and the 2D source cache were completed. The notebook explains each step and its recorded output.
- The source 2D U-Net reached **0.8545 mean Dice** on source validation at epoch 10. On the 19 African validation patients, it reached **0.7607 mean Dice** without African training.
- Fine-tuning with 20 African patients reached **0.7799 mean Dice** on African validation, but its boundary error increased. A size-aware correction experiment performed worse and is recorded as a negative result.
- The main notebook reports validation results. Guy Elvis's independent 2D baseline has already reported scores on the 19 African test patients. See the [completion experiment protocol](experiments/completion/README.md) for the team's separate comparison plan.

The scores above come from the main notebook's **validation** runs. Dice measures overlap. The independent runs below use their own checkpoints and training settings.

## Independent training and local demo

The [Guy Elvis experiments](experiments/guy-elvis/README.md) include source 2D, standard 5/10/20-patient fine-tuning, size-weighted 2D, three-slice 2.5D and small-component oversampling. The [comparison table](experiments/guy-elvis/results/all_models_comparison.csv) labels validation and test separately.

For the UI, use the original 2.5D model with the fixed volume-and-distance filter as the default and the standard 20-patient 2D model as the comparison. On 19 African validation patients, filtered 2.5D achieved **19.91 mm whole-tumor HD95** and **0.8001 mean Dice**. Filtered 2D achieved **24.05 mm** and **0.8014**, respectively. The **0.7502 test Dice** belongs to the unfiltered 20-patient 2D checkpoint.

Download the [two-model bundle on Google Drive](https://drive.google.com/file/d/1xK_zbtIj_PzuC95EQpziOfMspq-3Lc8t/view?usp=drive_link) and follow the [local UI setup guide](experiments/guy-elvis/ui/README.md). The ZIP includes the weights and a Python prediction interface. A prediction case needs four aligned BraTS-style NIfTI volumes.

## ijulu UI

The [ijulu UI](experiments/guy-elvis/ui/WEB_UI.md) adds a FastAPI server and browser viewer for the two shared research models. It supports four-modality NIfTI uploads, axial slice navigation, 2D/2.5D comparison, raw/filtered overlays, and volume statistics. Follow the linked guide to install the model bundle and run or containerise the app. MRI scans, predictions, credentials and model weights remain outside Git.

## Where to find things

- `brain_tumor_segmentation_project.ipynb`: main notebook with code, saved outputs, figures, and explanations. Training switches are off by default.
- `data/processed/manifests/`: patient lists and fixed split assignments. Use these same splits for fair comparisons.
- `data/processed/quality_control/`: saved file and geometry checks.
- `results/`: compact CSV tables exported from the notebook's saved validation outputs. See its README for metric definitions and limits.
- `experiments/guy-elvis/`: independent training code, aggregate results, and local inference setup.
- `experiments/completion/`: the group's label-efficiency and size-aware ablation protocol and runners.
- `Report/main.tex` and `Report/references.bib`: report source.

## Data and model files

Raw MRI scans, prepared image arrays, and trained model weights are intentionally excluded from Git. Each collaborator should obtain BraTS-GLI access through their own authorized Synapse account and obtain BraTS-Africa from the official TCIA collection. Put the BraTS-GLI ZIP in `data/` and African glioma patient folders in `data/raw/BraTS-Africa/95_Glioma/`. The notebook builds local caches under `~/AI4E_BraTS_cache/` and stores Colab checkpoints in Google Drive.

Do not regenerate the saved patient splits. The manifest paths are relative to the project root, so each teammate can use their own local project folder. Do not commit access tokens, raw scans, caches, or model weights.

