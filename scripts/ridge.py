"""Check that a proposed mesh edge follows one continuous surface ridge."""

import numpy as np


def connected(profiles):
    """Rows are edges, then 7 path samples and offsets -4..4 voxels.

    Start and end at offset zero. Allow one voxel of normal motion per
    step, and at most one unsupported interior sample. A missing sample
    must still be reachable from both ends. No switching between peaks
    just because they each pass a separate local maximum test.
    """
    if profiles.ndim != 3 or profiles.shape[1:] != (7, 9):
        raise ValueError("expected (edges,7,9) profiles")
    cost = np.full((len(profiles), 9), 10, dtype=np.int16)
    cost[:, 4] = 0
    for section in profiles.transpose(1, 0, 2):
        pad = np.pad(cost, ((0, 0), (1, 1)), constant_values=10)
        cost = np.minimum(np.minimum(pad[:, :-2], pad[:, 2:]), cost) + (section <= 60)
    return cost[:, 3:6].min(axis=1) <= 1
