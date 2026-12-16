"""CPU tests for the KITTI C entry point. No dataset or checkpoint needed."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from models.kitti_c import build_kitti_c, load_kitti_c
from tools.predict_kitti_c import prepare_image


class KittiCTest(unittest.TestCase):
    @torch.no_grad()
    def test_checkpoint_layout_and_outputs(self):
        model = build_kitti_c().eval()
        self.assertEqual(len(model.state_dict()), 540)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 37371680)
        self.assertEqual(model.spp._dense_rates.tolist(), [1, 2, 3, 4])
        p, main, d = model(torch.zeros(1, 3, 64, 128))
        self.assertEqual(p.shape, (1, 19, 8, 16))
        self.assertEqual(main.shape, (1, 19, 16, 32))
        self.assertEqual(d.shape, (1, 1, 8, 16))

    def test_reject_wrong_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'best.pt'
            path.write_bytes(b'wrong checkpoint')
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                load_kitti_c(path)

    def test_rgb_and_padding(self):
        x = prepare_image(np.array([[[0, 0, 255]]], dtype=np.uint8))
        self.assertEqual(x.shape, (1, 3, 384, 1280))
        self.assertAlmostEqual(x[0, 0, 0, 0].item(), (1 - 0.485) / 0.229, places=5)
        self.assertEqual(torch.count_nonzero(x).item(), 3)
        with self.assertRaises(ValueError):
            prepare_image(np.zeros((385, 1, 3), dtype=np.uint8))
