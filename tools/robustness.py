"""Compare conservative review to the original at 16 offsets of a 16-cell grid."""

import csv
from pathlib import Path
from itertools import product
import numpy as np
from scipy.ndimage import distance_transform_edt
from assisted import propagate


def assess(x, s, dy, dx):
    y, w = np.indices(s.shape)
    valid = np.isfinite(x).all(-1)
    slot = (
        valid
        & ((y - y.shape[0] // 2 - dy) % 16 == 0)
        & ((w - w.shape[1] // 2 - dx) % 16 == 0)
    )
    m = np.zeros_like(s, dtype="i1")
    m[slot & (s < 3)] = -1
    m[slot & (s > 8) & np.isfinite(s)] = 1
    good = valid & np.isfinite(s)
    if slot.any():
        good &= distance_transform_edt(~slot) > 4
    r = propagate(x, m)

    def removed(mask):
        return [int((good & mask & (s < 3)).sum()), int((good & mask & (s > 8)).sum())]

    return [int((m != 0).sum()), *removed(good), *removed(r > 0.1), *removed(r > 0.25)]


def run(group):
    rows = []
    files = sorted(Path(group).glob("*.npz"))
    for file in files:
        with np.load(file) as z:
            x, s = z["X"], abs(z["S"])
        for dy, dx in product(range(0, 16, 4), repeat=2):
            rows.append([file.stem, dy, dx, *assess(x, s, dy, dx)])
    with open(group + "_offsets.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "piece dy dx votes near far near_lost far_removed conservative_lost conservative_removed".split()
        )
        w.writerows(rows)
    a = np.array([r[3:] for r in rows]).reshape(len(files), 16, -1).sum(0)
    rates = a[:, 3:].reshape(16, 2, 2) / np.maximum(a[:, None, 1:3], 1)
    print(
        group,
        "min/median/max",
        np.round(np.percentile(rates, [0, 50, 100], axis=0), 3),
        "passes",
        ((rates[:, :, 0] <= 0.05) & (rates[:, :, 1] >= 0.2)).sum(0),
        flush=True,
    )
