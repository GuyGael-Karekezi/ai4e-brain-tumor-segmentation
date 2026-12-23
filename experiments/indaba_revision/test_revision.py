"""Regression checks for physical filter boundaries and patient pairing."""

import unittest

import numpy as np
import pandas as pd

from paired import compare
from sensitivity import case_scores


class RevisionChecks(unittest.TestCase):
    def test_physical_distance_and_expert_overlap(self):
        truth = np.zeros((30, 5, 5), dtype=np.uint8)
        truth[2:6, 1:4, 1:4] = 1
        truth[16, 2, 2] = 1
        pred = truth.copy()
        pred[25, 2, 2] = 1
        results = {(row["volume_mm3"], row["distance_mm"]): row
                   for row in case_scores(pred, truth, (2.0, 1.0, 1.0))}
        self.assertEqual(results[0, 0]["false_WT_components"], 1)
        self.assertEqual(results[3000, 20]["removed_expert_WT_voxels"], 1)
        self.assertEqual(results[3000, 20]["fully_lost_reference_WT_components"], 1)
        self.assertEqual(results[3000, 20]["false_WT_components"], 0)
        self.assertEqual(results[3000, 30]["removed_expert_WT_voxels"], 0)

    def test_shared_source_is_not_three_independent_patients(self):
        a = pd.DataFrame({"patient_id": range(19), "run": "source", "dice_WT": 0.75})
        b = pd.concat([a.assign(run=f"seed_{i}", dice_WT=v)
                       for i, v in enumerate([0.76, 0.77, 0.78])])
        result = compare(a, b, "dice_WT", np.random.default_rng(42))
        self.assertEqual(result["paired_patients"], 19)
        self.assertEqual(result["improved"], 19)
        self.assertAlmostEqual(result["delta"], 0.02)
        self.assertAlmostEqual(result["seed_sd"], 0.01)


if __name__ == "__main__":
    unittest.main()
