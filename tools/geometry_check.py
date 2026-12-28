"""Secondary diagnostic using Euclidean distance to nearby reference triangles.

This cannot distinguish windings. Unlike scoregrid, it has no dependence on the
direction taken through the grid, including for rotated growing stencils.
"""

import numpy as np
from scipy.spatial import cKDTree


def triangles(x):
    a, b, c, d = x[:-1, :-1], x[1:, :-1], x[:-1, 1:], x[1:, 1:]
    t = np.concatenate(
        [np.stack(v, -2).reshape(-1, 3, 3) for v in [(a, b, c), (d, c, b)]]
    )
    t = t[np.isfinite(t).all((1, 2))]
    lengths = np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2)
    return t[(lengths.max(1) < 45) & (lengths.min(1) > 1e-6)]


def dot(a, b):
    return (a * b).sum(-1)


def distance(pts, t):
    if not len(t):
        raise ValueError("No usable reference triangles")
    idx = cKDTree(t.mean(1)).query(pts, k=min(len(t), 16))[1].reshape(len(pts), -1)
    u, v, w = t[idx].transpose(2, 0, 1, 3)
    p = pts[:, None]

    def edge(a, b):
        d = b - a
        length = np.maximum(dot(d, d), 1e-12)
        closest = a + np.clip(dot(p - a, d) / length, 0, 1)[..., None] * d
        return np.linalg.norm(p - closest, axis=-1)

    n = np.cross(v - u, w - u)
    norm = np.linalg.norm(n, axis=-1)
    inside = norm > 1e-8
    for a, b in [(u, v), (v, w), (w, u)]:
        inside &= dot(np.cross(b - a, p - a), n) >= 0
    gap = abs(dot(p - u, n)) / np.maximum(norm, 1e-12)
    return np.minimum.reduce(
        [np.where(inside, gap, np.inf), edge(u, v), edge(v, w), edge(w, u)]
    ).min(1)
