"""Request a second round of checks without making any rejection permanent."""

from pathlib import Path
import argparse, csv
import numpy as np
from scipy.ndimage import distance_transform_edt
from assisted import propagate


def request(x, slots, score, budget, targeted=True):
    valid = np.isfinite(x).all(-1)
    if not slots.any() or budget <= 0:
        return np.zeros_like(valid)
    distance = distance_transform_edt(~slots)
    weight = 1 + 3 * np.exp(-0.5 * ((score - 0.25) / 0.12) ** 2) if targeted else 1
    selected = np.zeros_like(valid)
    y, w = np.indices(valid.shape)
    for _ in range(budget):
        available = valid & (distance >= 5)
        if not available.any():
            break
        k = np.argmax(np.where(available, distance * weight, -1))
        i, j = np.unravel_index(k, valid.shape)
        selected[i, j] = True
        distance = np.minimum(distance, np.hypot(y - i, w - j))
    return selected


def save(x, slots, marks, path):
    if (slots & ~np.isfinite(x).all(-1)).any():
        raise ValueError("Invalid review coordinates")
    score = propagate(x, marks)
    out = request(x, slots, score, (int(slots.sum()) + 3) // 4)
    with path.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "col", "z", "y", "x"])
        for i, j in np.argwhere(out):
            w.writerow([i, j, *x[i, j].round(3)])
    return out.sum()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mesh", type=Path)
    cli.add_argument(
        "votes", type=Path, help="CSV with row,col,vote including 0 for abstentions"
    )
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    x = np.load(a.mesh)["X"]
    slots = np.zeros(x.shape[:2], bool)
    marks = np.zeros(slots.shape, "i1")
    with a.votes.open() as f:
        for d in csv.DictReader(f):
            i, j, v = [int(d[k]) for k in ("row", "col", "vote")]
            if (
                not (
                    0 <= i < len(slots) and 0 <= j < slots.shape[1] and v in (-1, 0, 1)
                )
                or slots[i, j]
            ):
                raise ValueError("Invalid or duplicate vote")
            slots[i, j] = True
            marks[i, j] = v
    print(save(x, slots, marks, a.out), "follow-up requests")
