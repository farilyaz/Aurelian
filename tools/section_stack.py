"""Fetch compact XY stacks around suggested review points. Only needed for new material."""

import argparse, csv, sys
from pathlib import Path
import numpy as np


def fetch(regions, volume, dest, limit):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from shard import SVol

    v = SVol(volume, n=6)
    with regions.open() as f:
        rows = list(csv.DictReader(f))[:limit]
    if not rows:
        raise ValueError("No regions to review")
    dest.mkdir(exist_ok=True)
    for i, r in enumerate(rows):
        target = dest / f"{i:02d}.npz"
        center = np.rint([float(r[a]) for a in "zyx"]).astype(int)
        if target.exists():
            z = np.load(target)
            if not np.array_equal(z["center"], center) or str(z["volume"]) != volume:
                raise ValueError(
                    "Use a fresh directory for a different source or region list"
                )
            continue
        Y, X = np.mgrid[-128:128, -192:192]
        offsets = np.arange(-20, 21, 5)
        stacks = []
        for offset in offsets:
            points = np.stack([np.full_like(Y, offset), Y, X], -1) + center
            if (points < 0).any() or (points >= np.array(v.shape) - 1).any():
                raise ValueError("Crop exceeds scan bounds")
            stacks.append(v.sample(points).astype("u1"))
        np.savez_compressed(
            target,
            ct=stacks,
            center=center,
            offsets=offsets,
            volume=volume,
            cell=[int(r["row"]), int(r["col"])],
        )
        print(i, center, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("regions", type=Path)
    p.add_argument("volume")
    p.add_argument("dest", type=Path)
    p.add_argument("--limit", type=int, default=5)
    a = p.parse_args()
    fetch(a.regions, a.volume, a.dest, a.limit)
