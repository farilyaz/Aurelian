"""Recompute both methods with identical seed-neighborhood exclusions."""

import csv
from pathlib import Path
import numpy as np
from patch_transfer import inputs
from rescue import score
from geometry_check import triangles, distance


def evaluate(d, ref, r, c, faces):
    x = d["X"].astype(float)
    valid = np.isfinite(x).all(-1)
    assert valid.shape == (160, 190)
    if valid.sum() < 50:
        return [1, valid.sum(), 0, 0, 0, 0, 0, valid.sum()]
    s, ij = score(x, valid, ref, r, c)
    if "S" in d:
        np.testing.assert_allclose(d["S"], s, equal_nan=True)
    s[77:84, 92:99] = np.nan
    s[(abs(ij - [r, c]) < 4).all(-1)] = np.nan
    k = np.isfinite(s)
    dt = distance(x[k], faces) if k.any() else np.empty(0)
    return [
        0,
        valid.sum(),
        k.sum(),
        (abs(s) < 3).sum(),
        (abs(s) > 8).sum(),
        (dt < 3).sum(),
        (dt > 8).sum(),
        valid.sum() - k.sum(),
    ]


def compare():
    rows = []
    for i in range(6):
        ref, r, c, scroll, _ = inputs(i)
        faces = triangles(ref)
        for method, path in [
            ("original", f"benchmark/{scroll}_{i}.npz"),
            ("rotation", f"rescue/{scroll}_{i}.npz"),
            ("patch", f"patch_trials/site{i}.npz"),
        ]:
            if method == "rotation" and not Path(path).exists():
                continue
            with np.load(path) as d:
                rows.append(
                    [
                        i,
                        scroll,
                        method,
                        int(d["initial"]) if method == "patch" else "",
                        *evaluate(d, ref, r, c, faces),
                    ]
                )
                print(*rows[-1], flush=True)
    with open("patch_compare.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "site scroll method supported_start failed final scored near far triangle_near triangle_far excluded_or_unscored".split()
        )
        w.writerows(rows)


if __name__ == "__main__":
    compare()
