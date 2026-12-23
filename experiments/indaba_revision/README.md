# Indaba revision experiments

This directory uses the model and metric code pinned by the existing
[reviewer follow-up notebook](../guy-elvis/colab_reviewer_followup.ipynb).
Keep data, masks, checkpoint files and patient-level exports in private storage.

## Run in Colab

Run sections 1–3 of the reviewer follow-up notebook in the existing GPU
runtime. In a new cell, fetch these scripts and run the paired comparisons and
the source validation sweep. The paired analysis uses the Section 10 and 11
patient-level exports already in Drive. The sensitivity sweep reuses its own
cached masks on rerun.

```python
git_read(["-C", str(PROJECT_REPO), "fetch", REPO_URL, "main"])
revision_scripts = LOCAL_ROOT / "indaba_revision_scripts"
revision_scripts.mkdir(exist_ok=True)
script_names = ("paired.py", "predict_validation.py", "sensitivity.py", "test_revision.py")
for name in script_names:
    source_code = subprocess.check_output([
        "git", "-C", str(PROJECT_REPO), "show",
        f"FETCH_HEAD:experiments/indaba_revision/{name}",
    ])
    (revision_scripts / name).write_bytes(source_code)

env = dict(os.environ, PYTHONPATH=os.pathsep.join(
    map(str, (code_dir, snapshot / "experiments/completion"))
))
out = OUTPUT_ROOT / "revision_experiments"
cache = LOCAL_ROOT / "cache/processed_2d/target"
cohort = snapshot / "data/processed/manifests/brats_africa_glioma_splits.csv"

def run_revision(script, *args):
    subprocess.run([sys.executable, "-u", str(revision_scripts / script),
                    *map(str, args)], env=env, check=True)

run_revision("test_revision.py")
run_revision("paired.py", OUTPUT_ROOT / "reviewer_followup", out / "paired.csv")
run_revision("predict_validation.py", "--repo", snapshot, "--raw", RAW_ROOT,
             "--cache", cache, "--checkpoint", source_local, "--sha256", source_sha,
             "--out", out / "source_masks")
run_revision("sensitivity.py", "--cohort", cohort, "--cache", cache,
             "--predictions", out / "source_masks", "--out", out / "source_sensitivity")
```

For each adapted checkpoint, repeat the last two commands with its recorded
digest, `--radius 0` for 2D or `--radius 1` for 2.5D, and a separate output
folder. Do not average multiple runs as though they were independent patients.
`predict_validation.py` also exports per-case timing, peak allocated GPU
memory, trainable parameters and checkpoint bytes. Training-time measurements
require the original timing logs or a timed training run.

## Selection rule fixed before the sweep

Compare the 30 candidates and raw inference on the 19 validation patients.
A candidate is eligible if mean finite WT HD95 improves, macro Dice falls
by at most 0.001, no expert WT voxels are removed, and no region's infinite
or undefined HD95 count increases. Rank eligible candidates by lower
WT HD95, higher macro Dice, lower volume cutoff, then higher distance cutoff.
An empty eligible set leaves raw inference as the fallback. The original
3,000 mm³ and 20 mm filter remains fixed for all previously reported
comparisons. Any selected candidate is exploratory and is not applied to test
for selection.

## Lesion scoring

Use the upstream [BraTS 2023 evaluator](https://github.com/rachitsaluja/BraTS-2023-Metrics/blob/main/metrics.py)
with the `BraTS-SSA` preset. The adapter verifies the upstream file's Git blob,
exports aligned NIfTI with the cached RAS affine, and preserves official
lesion Dice and HD95. The script also reports detection summaries derived
from evaluator counts and separately counts complete region misses. The
upstream TP counts matched reference lesions, so derived precision and F1
use that count convention. Use a separate Python 3.11 environment with
`numpy<2`, `pandas==1.5.3`, SciPy, nibabel, connected-components-3d, and
surface-distance. The upstream evaluator requires the older pandas append API.

```bash
python experiments/indaba_revision/lesion.py --metrics /path/to/metrics.py \
  --cohort /path/to/brats_africa_glioma_splits.csv --cache /path/to/cache \
  --predictions /path/to/one_fixed_variant --split validation --out /path/to/output
```

The previously examined local test split is distinct from the challenge
leaderboard cohort. Scores on it cannot be used to claim leaderboard rank.

## Recorded annotation-budget draws

`python experiments/indaba_revision/budgets.py recorded_draws.csv output_dir`
requires the original regional Dice means for each draw, with columns
`budget,draw,dice_WT,dice_TC,dice_ET`. It retains the 0.01 tolerance,
reports the fraction of full-pool improvement recovered, and plots the
individual draws and descriptive t intervals. These intervals summarize
three runs and mix adaptation-subset and training variation. They are
not patient-bootstrap confidence intervals.
