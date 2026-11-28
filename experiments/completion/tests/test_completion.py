"""End-to-end checks on synthetic scans; no MRI data needed.

Run from experiments/completion:  python -m unittest discover -s tests -v
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import completion as c  # noqa: E402
import baseline as b  # noqa: E402


def write_fake_patient(root, pid, rng, with_small=True):
    import nibabel as nib

    folder = Path(root) / pid
    folder.mkdir(parents=True)
    affine = np.eye(4)
    brain = np.zeros((240, 240, 155), dtype=bool)
    brain[60:180, 50:190, 30:125] = True
    seg = np.zeros((240, 240, 155), dtype=np.uint8)
    seg[100:130, 100:130, 60:80] = 2
    seg[108:122, 108:122, 65:75] = 1
    seg[112:118, 112:118, 68:72] = 3
    if with_small:
        seg[150:154, 150:154, 90:93] = 2  # 48 mm3 satellite
    for m in b.MODALITIES:
        volume = np.where(brain, rng.normal(100, 10, brain.shape), 0).astype(np.float32)
        volume[seg > 0] += 40
        nib.save(nib.Nifti1Image(volume, affine), folder / f"{pid}-{m}.nii.gz")
    nib.save(nib.Nifti1Image(seg, affine), folder / f"{pid}-seg.nii.gz")


class CompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(0)
        cls.ids = {"adaptation": ["P-A1", "P-A2", "P-A3"], "validation": ["P-V1", "P-V2"], "test": ["P-T1"]}
        for split, ids in cls.ids.items():
            for pid in ids:
                write_fake_patient(cls.tmp / "raw" / "nested" / split, pid, rng)
        cls.target = pd.DataFrame([{"patient_id": pid, "split": s, "center": "X", "scanner": "S",
                                    "annotated_subregions": 3} for s, ids in cls.ids.items() for pid in ids])
        protocol = dict(c.DEFAULT_PROTOCOL, base_channels=4, epochs=2, samples_per_epoch=8, batch_size=4,
                        inference_batch_size=31, draws=2, budgets_A=[2], budgets_B=[2],
                        size_boost_candidates=[2.0, 5.0], tune_budget=2)
        cls.protocol_path = cls.tmp / "protocol.json"
        cls.protocol_path.write_text(json.dumps(protocol))
        draws = pd.DataFrame([{"draw": d, "position": i + 1, "patient_id": pid, "center": "X"}
                              for d in range(2) for i, pid in enumerate(cls.ids["adaptation"][::1 if d == 0 else -1])])
        cls.draws_path = cls.tmp / "draws.csv"
        draws.to_csv(cls.draws_path, index=False)
        cls._saved = (c.read_target, c.DRAWS_PATH)
        c.read_target = lambda: cls.target
        c.DRAWS_PATH = cls.draws_path
        source = c.RefinedUNet(4, False)
        cls.source_path = cls.tmp / "source_best.pt"
        torch.save({"model": source.base.state_dict()}, cls.source_path)
        cls.cache = cls.tmp / "cache"
        c.prepare_cache(cls.ids["adaptation"] + cls.ids["validation"], cls.tmp / "raw", cls.cache, log=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        c.read_target, c.DRAWS_PATH = cls._saved
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def context(self, runs):
        return c.Context(self.cache, runs, self.source_path, torch.device("cpu"), self.protocol_path)

    def test_cache_matches_baseline_contract(self):
        directory = self.cache / "P-V1"
        self.assertTrue(b.valid_cache(directory))
        mask = np.load(directory / "mask.npy")
        self.assertEqual(mask.shape, (155, 240, 240))
        self.assertEqual(int(mask[70, 115, 115]), 3)  # Z, X, Y after moving the slice axis first

    def test_loss_equals_baseline_without_weights(self):
        logits, target = torch.randn(2, 4, 32, 32), torch.randint(0, 4, (2, 32, 32))
        reference = b.dice_ce_loss(logits, target)
        self.assertTrue(torch.allclose(c.segmentation_loss(logits, target), reference))
        self.assertTrue(torch.allclose(c.segmentation_loss(logits, target, torch.ones(2, 32, 32)), reference))

    def test_size_weights_boost_only_small_components(self):
        mask = np.load(self.cache / "P-A1" / "mask.npy")
        weights = c.size_weight_map(mask, (1, 1, 1), 1000, 2.0)
        self.assertAlmostEqual(float(weights[91, 151, 151]), 1 + 2 * (1 - 48 / 1000), places=4)
        self.assertAlmostEqual(float(weights[70, 115, 115]), 1 + 2 * (1 - 144 / 1000), places=4)  # ET core is small
        self.assertEqual(float(weights[62, 101, 101]), 1.0)  # large whole tumour
        self.assertEqual(float(weights[0, 0, 0]), 1.0)

    def test_untrained_head_changes_nothing(self):
        model = c.RefinedUNet(4, True)
        x = torch.randn(1, 4, 240, 240)
        self.assertTrue(torch.equal(model(x), model.base(x)))

    def test_metrics_count_false_alarms_and_small_regions(self):
        truth = np.load(self.cache / "P-V1" / "mask.npy")
        prediction = truth.copy()
        prediction[91, 151:155, 151:155] = 0
        prediction[90:93, 150:154, 150:154] = 0  # miss the small satellite
        prediction[10:12, 10:12, 10:12] = 2  # distant false alarm
        row = c.patient_metrics(prediction, truth, (1, 1, 1))
        self.assertEqual(row["small_total_WT"], 1)
        self.assertEqual(row["small_found_WT"], 0)
        self.assertEqual(row["false_alarm_components_WT"], 1)
        self.assertEqual(c.region_metrics(truth > 0, truth > 0, (1, 1, 1))["dice"], 1.0)

    def test_postprocessing(self):
        source = np.zeros((10, 10, 10), np.uint8)
        source[2:5, 2:5, 2:5] = 2
        adapted = source.copy()
        adapted[3, 3, 3] = 3
        adapted[7:10, 7:10, 7:10] = 2  # 27 voxels, away from the source tumour
        filtered = c.remove_distant_islands(adapted, source, (1, 1, 1), min_mm3=10)
        self.assertEqual(int(filtered[8, 8, 8]), 0)
        self.assertEqual(int(filtered[3, 3, 3]), 3)
        fused = c.fuse_with_source(adapted, source)
        self.assertEqual(int(fused[8, 8, 8]), 0)
        self.assertEqual(int(fused[3, 3, 3]), 3)

    def test_draws_on_real_manifests(self):
        c.read_target, saved = self._saved[0], c.read_target
        try:
            draws = c.make_draws(c.read_target(), 3)
        finally:
            c.read_target = saved
        for draw in range(3):
            order = draws.loc[draws.draw == draw].sort_values("position").patient_id
            self.assertEqual(order.nunique(), 57)
        first20 = set(draws.loc[(draws.draw == 0) & (draws.position <= 20)].patient_id)
        manifest = set(pd.read_csv(c.MANIFESTS / "brats_africa_adaptation_20.csv").patient_id)
        self.assertEqual(first20, manifest)

    def test_full_pipeline_runs_summarizes_and_locks_test(self):
        runs = self.tmp / "runs"
        ctx = self.context(runs)
        quiet = lambda *_: None
        stage1 = c.tasks_for_stage(ctx.protocol, 1)
        self.assertEqual(len(stage1), 2 + 1 + 1 + 2 + 2)  # tune, pilot, source, A, B
        self.assertEqual([t["run_id"] for t in c.tasks_for_stage(ctx.protocol, 1, ["A"])],
                         ["standard_b00", "standard_b02_d0", "standard_b02_d1"])
        for task in stage1:
            c.run_task(task, ctx, log=quiet)
            self.assertTrue((runs / task["run_id"] / "DONE").exists())
            self.assertFalse((runs / task["run_id"] / "last.pt").exists())
        for kind in ("val", "val_tta", "val_fusion", "val_island_filter"):
            self.assertTrue((runs / "head_b02_d0" / kind / "summary.json").exists())
        self.assertTrue((runs / "head_b02_d0" / "epoch0_check.json").exists())
        c.run_task(stage1[0], ctx, log=quiet)  # finished runs are skipped
        chosen, scores = c.choose_size_boost(runs, ctx.protocol)
        self.assertIn(chosen, (2.0, 5.0))
        protocol = dict(ctx.protocol, size_boost=chosen)
        self.protocol_path.write_text(json.dumps(protocol))
        ctx = self.context(runs)
        stage2 = c.tasks_for_stage(ctx.protocol, 2)
        self.assertEqual(len(stage2), 2 * 2 - 1)
        for task in stage2:
            c.run_task(task, ctx, log=quiet)
        out = self.tmp / "summary"
        c.summarize([runs], out, protocol, log=quiet)
        for name in ("all_runs_validation.csv", "by_variant_and_budget.csv", "paired_vs_standard.csv",
                     "dice_by_tumour_size.csv", "postprocessing.csv", "label_efficiency_curve.png",
                     "annotation_savings.json"):
            self.assertTrue((out / name).exists(), name)
        with self.assertRaises(PermissionError):
            c.final_test(["standard_b02_d0"], ctx, [runs], self.tmp / "test", confirm="yes")
        c.prepare_cache(self.ids["test"], self.tmp / "raw", self.cache, log=quiet)
        result = c.final_test(["standard_b00", "standard_b02_d0"], ctx, [runs], self.tmp / "test",
                              confirm="RUN THE TEST SET ONCE", log=quiet)
        self.assertEqual(len(result), 2)
        with self.assertRaises(FileExistsError):
            c.final_test(["standard_b02_d0"], ctx, [runs], self.tmp / "test", confirm="RUN THE TEST SET ONCE")

    def test_summarize_on_fake_finished_runs(self):
        """Fast check of the reporting step: tiny volumes, every variant and post-processing kind."""
        root = self.tmp / "fake"
        cache, runs = root / "cache", root / "runs"
        rng = np.random.default_rng(1)
        ids = [f"F{i}" for i in range(6)]
        for i, pid in enumerate(ids):
            directory = cache / pid
            directory.mkdir(parents=True)
            mask = np.zeros((12, 16, 16), np.uint8)
            mask[3:3 + i % 4 + 2, 4:10, 4:10] = 2
            mask[4:6, 6:8, 6:8] = 3
            np.save(directory / "mask.npy", mask)
            (directory / "metadata.json").write_text(json.dumps({"spacing_mm": [1, 1, 1]}))
        specs = [("standard", 0, None, None, "A"), ("standard", 2, 0, None, "A"), ("standard", 2, 1, None, "A"),
                 ("standard", 57, 0, None, "A"), ("head", 2, 0, None, "B"), ("head", 2, 1, None, "B"),
                 ("size_weight", 2, 0, 2.0, "tune"), ("size_weight", 2, 1, 2.0, "B"),
                 ("head_size", 2, 0, 2.0, "B"), ("pilot_head", 2, 0, None, "diagnosis")]
        for variant, budget, draw, boost, purpose in specs:
            rid = c.run_id(variant, budget, draw, boost)
            run_dir = runs / rid
            run_dir.mkdir(parents=True)
            (run_dir / "config.json").write_text(json.dumps(dict(
                run_id=rid, variant=variant, budget=budget, draw=draw, boost=boost, purpose=purpose)))
            for kind in ("val", "val_tta", "val_fusion", "val_island_filter"):
                predictions = {}
                for pid in ids:
                    truth = np.load(cache / pid / "mask.npy")
                    noisy = truth.copy()
                    noisy[rng.random(truth.shape) < 0.02] = 2
                    predictions[pid] = noisy
                c.evaluate_predictions(predictions, ids, cache, 0.1, run_dir / kind)
            (run_dir / "DONE").write_text("done")
        out = root / "summary"
        protocol = dict(c.DEFAULT_PROTOCOL, budgets_B=[2], size_boost=2.0)
        c.summarize([runs, runs], out, protocol, log=lambda *_: None)  # same folder twice: duplicates dropped
        table = pd.read_csv(out / "all_runs_validation.csv")
        self.assertEqual(len(table), len(specs) * 4)
        savings = json.loads((out / "annotation_savings.json").read_text())
        self.assertIn("standard_mean_by_budget", savings)
        self.assertTrue((out / "label_efficiency_curve.png").stat().st_size > 0)
        paired = pd.read_csv(out / "paired_vs_standard.csv")
        self.assertEqual(set(paired.variant), {"head", "size_weight", "head_size"})

    def test_resume_after_interruption(self):
        runs = self.tmp / "runs_resume"
        ctx = self.context(runs)
        task = dict(variant="standard", budget=2, draw=1, boost=None, purpose="A", run_id="standard_b02_d1")
        original = c.finalize_run
        c.finalize_run = lambda *a, **k: None  # stop after training, as if the session ended
        try:
            c.run_task(task, ctx, log=lambda *_: None)
        finally:
            c.finalize_run = original
        self.assertTrue((runs / task["run_id"] / "last.pt").exists())
        messages = []
        c.run_task(task, ctx, log=messages.append)
        self.assertTrue((runs / task["run_id"] / "DONE").exists())


if __name__ == "__main__":
    unittest.main()
