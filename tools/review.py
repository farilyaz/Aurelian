"""Write an inspection overlay and mesh-to-volume coordinates before cutting."""

import csv, json
import numpy as np
from scipy.ndimage import label, distance_transform_edt
from PIL import Image


def export_review(folder, x, marks, scores, threshold):
    valid = np.isfinite(x).all(-1)
    mask = valid & (scores > threshold)
    regions, n = label(mask)
    a = np.zeros((*valid.shape, 3), dtype="u1")
    a[:] = [236, 235, 230]
    a[valid] = [31, 105, 104]
    a[mask] = [206, 85, 43]
    a[marks < 0] = [108, 238, 180]
    a[marks > 0] = [88, 20, 55]
    Image.fromarray(a).resize(
        (a.shape[1] * 4, a.shape[0] * 4), Image.Resampling.NEAREST
    ).save(folder / "review.png")
    np.savez_compressed(folder / "review.npz", score=scores, marks=marks, reject=mask)
    rows = []
    distance = distance_transform_edt(marks == 0)
    for i in range(1, n + 1):
        region = regions == i
        # Prefer high scores away from already reviewed locations.
        r, c = np.unravel_index(
            np.argmax(np.where(region, (distance + 1) * scores, -1)), mask.shape
        )
        rows.append(
            [
                int(region.sum()),
                int(r),
                int(c),
                *x[r, c].round(3).tolist(),
                int((region & (marks == 1)).sum()),
                round(float(scores[r, c]), 4),
            ]
        )
    with (folder / "regions.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["cells", "row", "col", "z", "y", "x", "wrong_votes", "score"])
        w.writerows(sorted(rows, reverse=True))
    # A cut can consume a whole connected piece when every vote is negative
    # about the proposed winding. Identify these cases before export.
    components, _ = label(valid)
    supported = np.unique(components[marks < 0])
    unsupported = mask & ~np.isin(components, supported)
    stats = dict(
        keep_votes=int((marks < 0).sum()),
        wrong_votes=int((marks > 0).sum()),
        flagged_without_keep=int(unsupported.sum()),
        valid=int(valid.sum()),
        flagged=int(mask.sum()),
        fraction=float(mask.sum() / max(1, valid.sum())),
        regions=n,
        threshold=threshold,
    )
    (folder / "review.json").write_text(json.dumps(stats, indent=2))
    return stats
