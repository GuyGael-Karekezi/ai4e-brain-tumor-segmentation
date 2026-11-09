# Saved project results

The CSV files here are compact copies of **rounded tables already displayed in the main notebook**. They are provided so teammates can inspect results without rerunning long Colab cells. The original per-patient CSVs and trained checkpoints were saved in the project's Google Drive during the experiments; they are not included in Git.

- `africa_validation_comparison.csv`: source-only model and standard 5-, 10-, and 20-patient fine-tuning on the **same 19 African validation patients**.
- `source_training_history.csv`: source-model training progress across 20 epochs. Source validation was run every other epoch, so those intervening cells are blank.
- `refinement_validation_comparison.csv`: six small correction-model runs on the same patients. These runs underperformed.
- `hd95_validation_summary.csv`: average boundary distance in millimeters for each model and region. **Lower is better.**
- `small_component_validation_summary.csv`: how many small expert-marked areas were found. This measures recall only and does not count false alarms.

**Region names:** WT = whole tumor (labels 1, 2, and 3); TC = tumor core (labels 1 and 3); ET = contrast-enhancing tumor (label 3). **Dice** measures overlap from 0 to 1; higher is better. `gain_pp` means percentage-point change in average Dice compared with source only. A 0.0192 Dice increase is 1.92 percentage points.

All tables here concern **validation**, not the reserved 19-patient African test group. Best epochs were selected using validation, so do not treat these tables as independent final test evidence. To reproduce full-precision or per-patient values, use the saved Drive CSVs referenced by the notebook.
