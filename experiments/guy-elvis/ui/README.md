# Local brain tumour segmentation models

For the browser application, follow the [ijulu UI guide](WEB_UI.md). It covers running the FastAPI server from this checkout and deploying its Docker image. The model handoff and validation notes remain below.

[Download the two-model bundle from Google Drive](https://drive.google.com/file/d/1xK_zbtIj_PzuC95EQpziOfMspq-3Lc8t/view?usp=drive_link). Run the commands below inside the extracted bundle, which includes the model weights and its own inference module. This repository also keeps the UI adapter source for review.

This bundle contains the standard 2D U-Net fine-tuned on 20 African patients and the original 2.5D U-Net fine-tuned on the same patients. The 2D model uses one slice at a time. The 2.5D model uses the previous, centre and next slices and predicts the centre slice. No training or reference segmentation is needed to use either model.

On 19 African validation patients, filtered 2D achieved mean Dice 0.8014 and whole-tumour HD95 24.05 mm. Filtered 2.5D achieved 0.8001 and 19.91 mm respectively and found one more small component in each of the three evaluated tumour regions. Use 2.5D with the filter as the default for the small-region demo and 2D as the comparison. These are research models and these figures are validation results.

## Run locally

Extract the ZIP and open a terminal in the folder with `segment.py`. Python 3.12 is recommended. Create a virtual environment if desired, then use the same Python interpreter for installation and execution.

```console
python -m pip install -r requirements.txt
python segment.py --model 2d --check
python segment.py --model 2.5d --check
```

One case consists of four aligned, skull-stripped, BraTS-style NIfTI volumes at 1 mm spacing and a shape of 240 × 240 × 155 after canonical orientation: native T1 (`t1n`), contrast-enhanced T1 (`t1c`), T2 (`t2w`), and T2-FLAIR (`t2f`). The loader reorients them to RAS and applies the training intensity normalization. A PNG, a JPEG, or a single MRI sequence is insufficient for prediction. Use a case the team has permission to use for the demo. This ZIP contains no scans or masks.

```console
python segment.py --model 2.5d --t1n "case-t1n.nii.gz" --t1c "case-t1c.nii.gz" --t2w "case-t2w.nii.gz" --t2f "case-t2f.nii.gz" --output-dir "predictions/25d"
```

Run the same command with `--model 2d --output-dir "predictions/2d"` to compare. CPU is the default. If PyTorch has working CUDA support, add `--device cuda`. Reduce `--batch-size` if memory is tight.

## Connect to the UI

Put the UI code beside `segment.py` or run with this folder on the Python import path. Load the models once, outside the prediction callback. Save the four case files to local paths and use a separate output directory for each case and model.

```python
from segment import load_model, predict_case

model, metadata = load_model("2.5d", device="cpu")  # Load once.
paths = predict_case(model, {
    "t1n": "case-t1n.nii.gz",
    "t1c": "case-t1c.nii.gz",
    "t2w": "case-t2w.nii.gz",
    "t2f": "case-t2f.nii.gz",
}, "predictions/case1/25d")
# paths["raw"] and paths["filtered"] are Path objects for the two saved masks.
```

For the viewer, load the mask and display MRI volume with NiBabel. Reorient the display volume with `nib.as_closest_canonical(nib.load(mri_path))` and check that the affine and shape match the mask before overlaying corresponding slices. Keep the same display transforms for the image and mask. Label values are **0** background, **1** necrotic/non-enhancing core, **2** edema/infiltrated tissue, and **3** enhancing tumour. Show a slice slider, model selector, and raw/filtered toggle. For the raw and filtered views, use the same inference result so switching the toggle requires no new model run.

The fixed filter operates on the whole predicted volume. It removes detached 26-connected tumour components smaller than 3,000 mm³ whose closest voxel is more than 20 mm from the largest predicted component. Remaining tissue labels are preserved. The filter is included in `segment.py`.

