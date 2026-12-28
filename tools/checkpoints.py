"""Create a review grid from mesh geometry alone. No distance labels or ink input."""

import argparse, csv, json
from pathlib import Path
import numpy as np


def generate(x, folder, pitch=16):
    if pitch < 1:
        raise ValueError("Pitch must be positive")
    h, w, _ = x.shape
    rows = []
    for row in range((h // 2) % pitch, h, pitch):
        for col in range((w // 2) % pitch, w, pitch):
            point = x[row, col]
            if np.isfinite(point).all() and (point >= 0).all():
                rows.append([row, col, *point.astype(float).round(3).tolist()])
    if not rows:
        raise ValueError("No review points at this spacing")
    rows.sort(key=lambda a: (a[0] - h // 2) ** 2 + (a[1] - w // 2) ** 2)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "regions.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "col", "z", "y", "x"])
        writer.writerows(rows)
    np.savez_compressed(
        folder / "review.npz",
        marks=np.zeros((h, w), "i1"),
        reject=np.zeros((h, w), bool),
    )
    (folder / "review.json").write_text(
        json.dumps(dict(initial=True, pitch=pitch, count=len(rows)))
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mesh", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pitch", type=int, default=16)
    args = p.parse_args()
    print(len(generate(np.load(args.mesh)["X"], args.output, args.pitch)), "locations")
