"""Separate assisted simulation. Never used in the autonomous benchmark."""

import numpy as np
from assisted import propagate
from scipy.ndimage import distance_transform_edt


def trial(x, s, pitch=16):
    # Fixed grid, no adaptive picking. Blank or ambiguous locations get no vote.
    y, w = np.indices(s.shape)
    sample = ((y - y.shape[0] // 2) % pitch == 0) & ((w - w.shape[1] // 2) % pitch == 0)
    valid = np.isfinite(x).all(-1)
    slots = sample & valid
    marks = np.zeros_like(s, dtype="i1")
    marks[slots & (s < 3)] = -1
    marks[slots & (s > 8) & np.isfinite(s)] = 1
    test = valid & np.isfinite(s) & (distance_transform_edt(~slots) > 4)
    score = propagate(x, marks)
    return slots, marks, test, score
