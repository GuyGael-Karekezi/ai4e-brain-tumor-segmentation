# Guy Elvis's experiments

This folder is reserved for Guy Elvis's independently run baseline and follow-up experiments. Keep his notebook and results separate from the main project notebook so both approaches remain easy to compare.

Suggested files:

- `baseline.ipynb` — code and short explanations of his data preparation, model, and training.
- `results.csv` — one row per experiment, with columns such as `method`, `dataset`, `split`, `patients`, `wt_dice`, `tc_dice`, `et_dice`, `mean_dice`, and `notes`.
- `figures/` — small result plots or example predictions that can be shared under the dataset terms.

For a fair comparison, record the exact patient split, whether the score is **validation or test**, the model checkpoint selected, preprocessing, training settings, and how empty tumor regions were scored. Use the saved project split files when possible. If Guy Elvis used different patients or a different test set, report his results as a separate experiment rather than placing them in the same comparison table.

Do not commit raw MRI scans, access tokens, prepared image caches, or large model weights. Each contributor can commit to a separate branch and open a pull request so changes to the main notebook do not conflict.
