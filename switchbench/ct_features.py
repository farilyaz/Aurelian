"""Look for through-sheet intensity phase drift across a traced surface."""

import numpy as np
from scipy.ndimage import gaussian_filter


def profile_cues(x, profiles):
    k = np.isfinite(x).all(-1)
    profiles = profiles.astype("f4")
    assert profiles.shape == (k.sum(), 17)
    out = []

    def add(vals):
        field = np.zeros(k.shape, "f4")
        field[k] = np.nan_to_num(vals)
        out.append(field[k])
        for s in (1.6, 4.5):
            out.append((gaussian_filter(field, s) / weights[s])[k])

    weights = {
        s: np.maximum(gaussian_filter(k.astype("f4"), s), 0.01) for s in (1.6, 4.5)
    }
    level = profiles.mean(1)
    contrast = profiles.std(1)
    z = (profiles - level[:, None]) / (contrast[:, None] + 1)
    add(contrast)
    add(z[:, 8])
    add(z[:, 7:10].mean(1))
    add(abs(z[:, 7] - z[:, 9]))
    add(z[:, 8] - 0.5 * (z[:, 6] + z[:, 10]))
    add(np.abs(np.argmax(z[:, 5:12], axis=1) - 3))
    # Changes in CT profile shape and best alignment between nearby traces.
    ids = np.full(k.shape, -1)
    ids[k] = np.arange(k.sum())
    row, col = np.nonzero(k)
    for r in (1, 3, 6):
        cross = np.zeros((len(row), 4), "f4")
        for dy, dx in ((0, r), (r, 0)):
            ok = (row + dy < len(k)) & (col + dx < k.shape[1])
            a = np.flatnonzero(ok)
            b = ids[row[a] + dy, col[a] + dx]
            a, b = a[b >= 0], b[b >= 0]
            if not len(a):
                continue
            for ii in range(0, len(a), 25000):
                u, v = a[ii : ii + 25000], b[ii : ii + 25000]
                left = z[u, 4:13]
                right = z[v]
                errors = np.stack(
                    [
                        np.mean((left - right[:, i : i + 9]) ** 2, axis=1)
                        for i in range(9)
                    ],
                    axis=1,
                )
                direct = errors[:, 4]
                best = errors.min(1)
                shift = abs(errors.argmin(1) - 4)
                stats = np.stack([direct, direct - best, shift, best], axis=1)
                cross[u] = np.maximum(cross[u], stats)
                cross[v] = np.maximum(cross[v], stats)
        for a in cross.T:
            add(a)
    return np.array(out, dtype="f4").T
