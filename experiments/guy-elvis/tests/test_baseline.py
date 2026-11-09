"""Meaningful CPU checks for model/data/metrics/checkpoint behavior.

Run: python -m unittest discover -s tests -v
NiBabel-dependent tests run when that optional test dependency is available.
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import baseline as b
torch.set_num_threads(2)

class ModelAndMetricTests(unittest.TestCase):

    def test_logits_features_loss_and_gradient(self):
        b.seed_everything(7)
        model = b.UNet2D(base_channels=2)
        logits, features = model(torch.randn(2, 4, 32, 32), return_features=True)
        self.assertEqual(tuple(logits.shape), (2, 4, 32, 32))
        self.assertEqual(tuple(features.shape), (2, 2, 32, 32))
        loss = b.dice_ce_loss(logits, torch.randint(4, (2, 32, 32)))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.classifier.weight.grad.abs().sum().item(), 0)

    def test_regions_and_empty_policy(self):
        truth = np.zeros((5, 5, 5), dtype=np.uint8)
        truth[1, 1, 1], truth[2, 2, 2], truth[3, 3, 3] = (1, 2, 3)
        prediction = np.zeros_like(truth)
        prediction[1, 1, 1] = 1
        scores = b.patient_metrics(prediction, truth)
        self.assertAlmostEqual(scores['dice_WT'], 0.5)
        self.assertAlmostEqual(scores['dice_TC'], 2 / 3)
        self.assertEqual(scores['dice_ET'], 0)
        empty = np.zeros_like(truth, dtype=bool)
        self.assertEqual(b.binary_dice(empty, empty), 1)
        self.assertTrue(np.isnan(b.hd95_mm(empty, empty)))
        self.assertTrue(np.isinf(b.hd95_mm(truth > 0, empty)))

    def test_hd95_spacing_and_small_components(self):
        a = np.zeros((8, 8, 8), dtype=bool)
        a[2:4, 2:4, 2:4] = True
        c = np.roll(a, 1, axis=0)
        self.assertAlmostEqual(b.hd95_mm(a, c, spacing=(2, 1, 1)), 2.0)
        a[6, 6, 6] = True
        self.assertEqual(b.small_component_counts(c & a, a, (1, 1, 1), max_mm3=8), (1, 2))

    def test_sampling_balance_and_epoch_seed(self):
        frame = pd.DataFrame({'tumor_pixels': [0, 0, 4, 7]})
        sampler = b.BalancedSliceSampler(frame, 20, seed=42)
        first = list(sampler)
        self.assertEqual(sum((i >= 2 for i in first)), 10)
        self.assertEqual(first, list(sampler))
        sampler.epoch = 1
        self.assertNotEqual(first, list(sampler))

    def test_summary_preserves_hd95_failures(self):
        empty = np.zeros((4, 4, 4), dtype=np.uint8)
        tumor = empty.copy()
        tumor[1, 1, 1] = 3
        records = [b.patient_metrics(empty, empty, detailed=True), b.patient_metrics(empty, tumor, detailed=True)]
        summary = b.summarize_metrics(pd.DataFrame(records))
        self.assertEqual(summary['hd95_ET_infinite_n'], 1)
        self.assertEqual(summary['hd95_ET_both_empty_n'], 1)
        self.assertIsNone(summary['hd95_ET_finite_mean_mm'])
        self.assertEqual(summary['dice_ET_present_mean'], 0)
        json.dumps(summary, allow_nan=False)

class CacheAndTrainingTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def make_small_cache(self):
        directory = self.root / 'cache' / 'patient'
        directory.mkdir(parents=True)
        generator = np.random.default_rng(7)
        x = generator.normal(size=(4, 4, 32, 32)).astype(np.float16)
        y = np.zeros((4, 32, 32), dtype=np.uint8)
        y[:2, 10:18, 10:18] = 3
        np.save(directory / 'images.npy', x)
        np.save(directory / 'mask.npy', y)
        b.atomic_json(directory / 'metadata.json', {'spacing_mm': [1, 1, 1], 'ras_affine': np.eye(4).tolist()})
        index = pd.DataFrame({'patient_id': ['patient'] * 4, 'slice': list(range(4)), 'tumor_pixels': [64, 64, 0, 0]})
        return (index, pd.DataFrame({'patient_id': ['patient']}))

    def test_augmentation_keeps_mask_aligned_and_cache_unchanged(self):
        index, _ = self.make_small_cache()
        directory = self.root / 'cache' / 'patient'
        y = np.load(directory / 'mask.npy')
        x = np.broadcast_to((y > 0)[:, None], (4, 4, 32, 32)).astype(np.float16).copy()
        np.save(directory / 'images.npy', x)
        dataset = b.SliceDataset(index, self.root / 'cache', augment=True)
        for _ in range(8):
            image, mask = dataset[0]
            np.testing.assert_array_equal(image[0].numpy() != 0, mask.numpy() != 0)
        np.testing.assert_array_equal(np.load(directory / 'images.npy'), x)
        dataset.open_arrays.clear()

    def test_epoch_resume_matches_uninterrupted_training(self):
        index, frame = self.make_small_cache()
        cache = self.root / 'cache'
        device = torch.device('cpu')
        config = {'seed': 42, 'learning_rate': 0.001, 'weight_decay': 1e-05, 'epochs': 2, 'samples_per_epoch': 4, 'batch_size': 2, 'inference_batch_size': 2}
        b.seed_everything(11)
        uninterrupted = b.UNet2D(2)
        loader = b.make_loader(index, cache, 2, 4, 42)
        b.fit(uninterrupted, loader, frame, cache, device, self.root / 'continuous', config)
        loader.dataset.open_arrays.clear()
        expected = {k: value.clone() for k, value in uninterrupted.state_dict().items()}
        b.seed_everything(11)
        interrupted = b.UNet2D(2)
        loader = b.make_loader(index, cache, 2, 4, 42)
        original_evaluate, calls = (b.evaluate, [])

        def fail_second_validation(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError('simulated interruption')
            return original_evaluate(*args, **kwargs)
        with patch.object(b, 'evaluate', side_effect=fail_second_validation):
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                b.fit(interrupted, loader, frame, cache, device, self.root / 'resumed', config)
        loader.dataset.open_arrays.clear()
        replacement = b.UNet2D(2)
        loader = b.make_loader(index, cache, 2, 4, 42)
        b.fit(replacement, loader, frame, cache, device, self.root / 'resumed', config, resume=True)
        for name, value in replacement.state_dict().items():
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
        checkpoint = b.load_weights(b.UNet2D(2), self.root / 'resumed' / 'last.pt')
        self.assertEqual(checkpoint['epoch'], 1)
        loader.dataset.open_arrays.clear()
if __name__ == '__main__':
    unittest.main()
