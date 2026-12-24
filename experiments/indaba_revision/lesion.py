"""Score cached masks with the upstream BraTS 2023 SSA evaluator."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pandas as pd


UPSTREAM_BLOB = "e1a00f45c6d2602165c234aecd180bf552d5d8a2"
REGIONS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}


class ScorerFrame(pd.DataFrame):
    @property
    def _constructor(self):
        return ScorerFrame

    def append(self, other):
        return pd.concat([self, other])

    def replace(self, to_replace, value, **kwargs):
        # The upstream scorer replaces positive infinity with its HD95
        # penalty. The matched lesion IDs are arrays, not scalar metrics.
        lesion_ids = "predicted_lesion_numbers"
        if lesion_ids in self.columns and to_replace == np.inf and not kwargs:
            return self.assign(**{
                column: self[column].replace(to_replace, value)
                for column in self.columns if column != lesion_ids
            })
        return super().replace(to_replace, value, **kwargs)


def load_official(path):
    payload = path.read_bytes()
    header = f"blob {len(payload)}\0".encode()
    if hashlib.sha1(header + payload).hexdigest() != UPSTREAM_BLOB:
        raise ValueError("Expected the pinned upstream BraTS 2023 metrics.py Git blob")
    spec = importlib.util.spec_from_file_location("brats_2023_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.pd = SimpleNamespace(DataFrame=ScorerFrame)
    if not hasattr(np, "Inf"):
        # Older surface-distance uses this alias when one mask is empty.
        # This adapter runs in its own scoring process.
        np.Inf = np.inf
    compute_surface_distances = module.surface_distance.compute_surface_distances

    def compute_binary_surface_distances(mask_gt, mask_pred, spacing_mm):
        # The upstream scorer supplies binary masks cast to integer.
        return compute_surface_distances(np.asarray(mask_gt, dtype=bool),
                                         np.asarray(mask_pred, dtype=bool), spacing_mm)

    module.surface_distance.compute_surface_distances = compute_binary_surface_distances
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Directory of aligned Z,X,Y masks for one fixed model/variant")
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true", help="Score one case, without writing results")
    args = parser.parse_args()
    upstream = load_official(args.metrics)
    cohort = pd.read_csv(args.cohort)
    ids = sorted(cohort.loc[cohort.split.eq(args.split), "patient_id"])
    if len(ids) != 19 or not cohort.patient_id.is_unique:
        raise ValueError("Expected a fixed, disjoint 19-patient split")
    rows = []
    with TemporaryDirectory() as tmp:
        pred_path, ref_path = Path(tmp) / "pred.nii.gz", Path(tmp) / "ref.nii.gz"
        if args.smoke_test:
            empty = np.zeros((16, 16, 16), dtype=np.uint8)
            reference = empty.copy()
            reference[4:10, 4:10, 4:10] = 3
            nib.save(nib.Nifti1Image(empty, np.eye(4)), pred_path)
            nib.save(nib.Nifti1Image(reference, np.eye(4)), ref_path)
            missed = upstream.get_LesionWiseResults(str(pred_path), str(ref_path), "BraTS-SSA")
            if (len(missed) != 3 or set(missed.Labels) != set(REGIONS)
                    or not missed.LesionWise_Score_Dice.eq(0).all()
                    or not missed.LesionWise_Score_HD95.eq(374).all()):
                raise RuntimeError("Expected an official 374 mm penalty in every missed tumor region")
            print("Empty-prediction penalty smoke test passed")
        for patient in ids:
            folder = args.cache / patient
            affine = np.asarray(json.loads((folder / "metadata.json").read_text())["ras_affine"])
            prediction = np.load(args.predictions / f"{patient}.npy", allow_pickle=False)
            truth = np.load(folder / "mask.npy", allow_pickle=False)
            if truth.shape != prediction.shape or truth.ndim != 3:
                raise ValueError(f"Unaligned arrays for {patient}")
            for array, path in ((prediction, pred_path), (truth, ref_path)):
                nib.save(nib.Nifti1Image(np.moveaxis(array, 0, -1).astype(np.uint8), affine), path)
            scores = upstream.get_LesionWiseResults(str(pred_path), str(ref_path), "BraTS-SSA")
            for row in scores.to_dict("records"):
                labels = REGIONS[row["Labels"]]
                rows.append(dict(split=args.split, patient_id=patient, **row,
                                 complete_region_miss=bool(np.isin(truth, labels).any()
                                                           and not np.isin(prediction, labels).any())))
            if args.smoke_test:
                if len(scores) != 3 or set(scores.Labels) != set(REGIONS):
                    raise RuntimeError("Expected one official score row for each tumor region")
                print("Official evaluator smoke test passed")
                return
    cases = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    cases.to_csv(args.out / "lesion_per_patient.csv", index=False)
    summary = []
    for region, group in cases.groupby("Labels"):
        tp, fp, fn = (group[key].sum() for key in ("Num_TP", "Num_FP", "Num_FN"))
        summary.append(dict(
            region=region, patients=len(group), lesion_dice=group.LesionWise_Score_Dice.mean(),
            lesion_hd95_mm=group.LesionWise_Score_HD95.mean(),
            detection_sensitivity=tp / (tp + fn) if tp + fn else np.nan,
            detection_precision=tp / (tp + fp) if tp + fp else np.nan,
            detection_f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
            fp_per_patient=fp / len(group), fn_per_patient=fn / len(group),
            complete_region_misses=int(group.complete_region_miss.sum())))
    pd.DataFrame(summary).to_csv(args.out / "lesion_summary.csv", index=False)


if __name__ == "__main__":
    main()
