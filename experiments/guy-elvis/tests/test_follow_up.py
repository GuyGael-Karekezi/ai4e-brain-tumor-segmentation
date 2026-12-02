from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch

import baseline as b
from size_aware_experiment import component_weights
from train_25d import initialize_from_2d
from train_25d_oversampling import SmallComponentSampler
from ui.segment import filter_mask
from validate_postprocessing import filter_predictions


class FollowUpTests(unittest.TestCase):
    def test_neighbor_initialization_matches_2d_logits(self):
        source = b.UNet2D(2).eval()
        context = b.UNet2D(2, context_radius=1).eval()
        x = np.random.default_rng(2).normal(size=(3, 4, 32, 32)).astype(np.float32)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'source.pt'
            torch.save({'model': source.state_dict()}, path)
            initialize_from_2d(context, path)
        stacked = b.slice_batch(x, 0, 3, 1)
        np.testing.assert_array_equal(stacked[0, :4], x[0])
        np.testing.assert_array_equal(stacked[-1, 8:], x[-1])
        with torch.inference_mode():
            torch.testing.assert_close(source(torch.from_numpy(x)), context(torch.from_numpy(stacked)),
                                       atol=4e-5, rtol=1e-5)

    def test_oversampler_has_three_disjoint_pools(self):
        index = pd.DataFrame({'tumor_pixels': [0, 0, 2, 3, 4, 5]})
        sampler = SmallComponentSampler(index, [np.array([4]), np.array([5])], 32, 42)
        values = np.array(list(sampler))
        self.assertEqual((values < 2).sum(), 16)
        self.assertEqual(((values >= 2) & (values < 4)).sum(), 8)
        self.assertEqual((values >= 4).sum(), 8)
        self.assertEqual(values.tolist(), list(sampler))

    def test_loss_weights_and_ui_filter(self):
        mask = np.zeros((48, 32, 32), dtype=np.uint8)
        mask[2:12, 2:12, 2:12] = 2
        mask[40:43, 4:7, 4:7] = 3
        weights = component_weights(mask, 1.0)
        self.assertEqual(weights[0, 0, 0], 1)
        self.assertGreater(weights[41, 5, 5], weights[5, 5, 5])
        expected = filter_predictions(mask, (1, 1, 1))['volume_and_distance']
        np.testing.assert_array_equal(filter_mask(mask, (1, 1, 1)), expected)
        self.assertEqual(expected[41, 5, 5], 0)
        self.assertEqual(expected[5, 5, 5], 2)
