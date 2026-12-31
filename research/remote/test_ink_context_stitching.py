"""Regression coverage for wider receptive fields in the surface scanner."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

import ink_reading_panel
from ink_cross_scroll import SlabNet
from ink_reflect_train import ContextNet


class ConstantTexture:
    def predict_proba(self, values):
        return np.full((len(values), 2), .5)


class ContextStitchingTest(unittest.TestCase):
    def test_constant_ct_has_no_uncovered_seams(self):
        torch.set_num_threads(2)
        raw = np.full((9, 256, 256), 128, dtype=np.uint8)
        nets = {"center_cnn": ContextNet(1).eval(), "depth_cnn": SlabNet(9).eval()}
        with patch.multiple(ink_reading_panel, HEIGHT=256, WIDTH=256):
            scores, covered = ink_reading_panel.scan(raw, np.ones((256, 256), bool), nets, ConstantTexture())
        self.assertTrue(covered.all())
        self.assertTrue(np.isfinite(scores["center_cnn"]).all())
        self.assertLess(float(np.ptp(scores["center_cnn"])), 1e-6)


if __name__ == "__main__":
    unittest.main()
