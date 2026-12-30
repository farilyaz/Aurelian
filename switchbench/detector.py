"""Aurelian. Surface geometry only, 20-voxel tifxyz patches, XYZ order."""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree


def mag(x):
    return np.linalg.norm(x, axis=-1)


def unit(v, m=None):
    if m is None:
        m = mag(v)
    return v / np.maximum(m[..., None], 1e-9)


def features(x):
    """Multiscale flank mismatch, strain and normal rotation. No absolute positions."""
    valid = np.isfinite(x).all(-1)
    fields = []
    baseline = np.zeros(valid.shape)

    def add(a):
        a = np.nan_to_num(a)
        fields.append(a[valid])
        for s in (1.4, 4):
            fields.append((gaussian_filter(a, s) / weights[s])[valid])

    weights = {
        s: np.maximum(gaussian_filter(valid.astype(float), s), 0.01) for s in (1.4, 4)
    }
    for r in (1, 2, 4, 7):
        # Local normal from chords at this scale. The two outer flanks are
        # extrapolated halfway back to the center, cancelling constant bend.
        pad = np.pad(
            x, ((2 * r, 2 * r), (2 * r, 2 * r), (0, 0)), constant_values=np.nan
        )

        def at(a, b):
            i, j = 2 * r + a, 2 * r + b
            return pad[i : i + len(x), j : j + x.shape[1]]

        u, v = at(r, 0) - at(-r, 0), at(0, r) - at(0, -r)
        n = unit(np.cross(u, v))
        vals = []
        for a, b in ((r, 0), (0, r)):
            left, right = at(-a, -b), at(a, b)
            f, g = left - at(-2 * a, -2 * b), at(2 * a, 2 * b) - right
            dl, dr = x - left, right - x
            mdl, mdr, mf, mg = mag(dl), mag(dr), mag(f), mag(g)
            bend = mag(unit(dl, mdl) - unit(dr, mdr))
            offset = (right - left) - (f + g)
            tilt = mag(unit(f, mf) - unit(g, mg))
            delta = abs((offset * n).sum(-1))
            vals.append(
                [
                    bend,
                    abs(mdl - mdr),
                    abs((mdl + mdr) / (40 * r) - 1),
                    delta,
                    delta / (1 + 5 * tilt),
                    tilt,
                    mag(offset) / (20 * r),
                ]
            )
        for j, (a, b) in enumerate(zip(*vals)):
            obs = np.fmax(a, b)
            add(obs)
            if r == 1 and j == 0:
                baseline = np.nan_to_num(obs)
        add(abs((unit(u) * unit(v)).sum(-1)))
        # Opposite rotations of the normals mark an S-shaped transfer.
        for a, b in ((r, r), (r, -r)):
            add(abs(((at(a, b) + at(-a, -b) - 2 * x) * n).sum(-1)))
    return np.array(fields, dtype="f4").T, baseline[valid]


def alarms(x, values, cut, separation=145, sigma=1.15, footprint=5):
    """Peak selection, followed by physical suppression (1.392 mm).

    `sigma` smooths the score field and `footprint` is the local-maximum
    neighbourhood size. The tuned setting (sigma=0.8, footprint=3) preserves
    sharper peaks and raises recall at a moderate false-alarm cost; the
    defaults reproduce the frozen December results.
    """
    valid = np.isfinite(x).all(-1)
    field = np.zeros(valid.shape)
    field[valid] = values
    field = gaussian_filter(field, sigma) / np.maximum(
        gaussian_filter(valid.astype(float), sigma), 0.05
    )
    field[~valid] = -1
    keep = valid & (field >= cut) & (field == maximum_filter(field, footprint))
    idx = np.argsort(-field[keep], kind="stable")
    picks = []
    for p in x[keep][idx]:
        if all(np.linalg.norm(p - q) > separation for q in picks):
            picks.append(p)
    return np.array(picks).reshape(-1, 3).tolist()


def training(x, events, negatives):
    """Only confirmed v0 transitions and negative runs may supervise the fit."""
    points = x[np.isfinite(x).all(-1)]

    def dist(p):
        return (
            cKDTree(np.concatenate(p)).query(points)[0]
            if p
            else np.full(len(points), np.inf)
        )

    pos = dist([e.points for e in events if e.status == "confirmed"])
    neg = dist([g.verts for g in negatives if g.status == "confirmed"])
    return np.where(pos <= 57, 1, np.where((neg < 55) & (pos > 130), 0, -1))
