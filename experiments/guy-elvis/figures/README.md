# Aggregate baseline figures

These plots contain aggregate numerical results only, with no MRI images, masks, patient identifiers or per-patient scores.

- `test_dice_by_budget.png`: WT, TC, ET and mean Dice on the same 19 test patients.
- `training_validation_curves.png`: source and target validation in separate panels; dots mark selected epochs.

Regenerate from this directory's parent with `python scripts/summarize_results.py`. Inputs are saved aggregate reports, histories and the shared source split for scan/subject counts.
