"""Restart a stalled trace from a supported, connected neighborhood."""

import numpy as np
from scipy.ndimage import label


def initialize(t, grid, row, col, sampler=None):
    if sampler is None:
        from front import snap as sampler
    dy, dx = np.mgrid[-2:3, -2:3]
    y, x = row + dy, col + dx
    inside = (y >= 0) & (x >= 0) & (y < grid.shape[0]) & (x < grid.shape[1])
    patch = np.full((5, 5, 3), np.nan)
    patch[inside] = grid[y[inside], x[inside]]
    # Reject incompatible grid scales, folds and invalid tifxyz points.
    expected = t.p + 20 * (dy[..., None] * t.e[0] + dx[..., None] * t.e[1])
    valid = (patch >= 0).all(-1) & (np.linalg.norm(patch - expected, axis=-1) < 15)
    if not valid[2, 2]:
        return 0
    p = patch[valid]
    q, ok, _ = sampler(t.V, p, np.broadcast_to(t.n, p.shape), far=3.5)
    patch[valid] = q
    valid[valid] = ok & (np.linalg.norm(q - p, axis=1) <= 4)
    components, _ = label(valid)
    if not valid[2, 2]:
        return 0
    keep = components == components[2, 2]
    if keep.sum() < 7 or np.linalg.matrix_rank(np.stack([dy[keep], dx[keep]])) < 2:
        return 0
    idx = (t.GH // 2 + dy[keep], t.GW // 2 + dx[keep])
    t.X[idx] = patch[keep]
    t.st[idx] = 1
    return int(keep.sum())
