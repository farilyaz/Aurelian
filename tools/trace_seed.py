"""Start from a verified coordinate on an existing tifxyz or NPZ mesh, then grow on M7."""

import argparse, json
from pathlib import Path
import numpy as np


def seed_frame(x, row, col):
    if not (0 <= row < len(x) and 0 <= col < x.shape[1]):
        raise ValueError("Seed is outside this grid")
    p = x[row, col].astype(float)
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Seed must be a valid mesh point")
    patch = x[max(0, row - 3) : row + 4, max(0, col - 3) : col + 4].astype(float)
    patch[(patch < 0).any(-1)] = np.nan
    if min(patch.shape[:2]) < 2:
        raise ValueError("Insufficient neighborhood for a tangent")
    a, b = [np.nanmean(g, axis=(0, 1)) for g in np.gradient(patch, axis=(0, 1))]
    n = np.cross(a, b)
    if not np.isfinite(n).all() or np.linalg.norm(n) < 1e-7:
        raise ValueError("Cannot determine a surface normal here")
    n /= np.linalg.norm(n)
    mean = np.nanmean(patch, axis=(0, 1))
    return p.round(4), n.round(4), a.round(4), float((mean - p) @ n)


def load_grid(path):
    if path.is_dir():
        import tifffile

        return np.stack([tifffile.imread(path / f"{axis}.tif") for axis in "zyx"], -1)
    return np.load(path)["X"]


def trace(x, row, col, scroll, vid, rounds, rotate, patch_on_stall=False):
    from rescue import choose, Tr, volume, start, grow
    from front import USE_RIDGE

    if USE_RIDGE:
        raise ValueError("Use TRACE_RIDGE=0 for this workflow")
    p, n, u, offset = seed_frame(x, row, col)
    v = volume(scroll, vid)
    if (p < 70).any() or (p > np.array(v.shape) - 70).any():
        raise ValueError("Seed outside usable volume")

    def extend(axis):
        t = Tr(v, p, n, axis, 160, 190)
        if start(t):
            grow(t, rounds, log=0)
        return t

    t = extend(u)
    first = int(t.st.sum())
    angle = 0.0
    attempted = bool(rotate and first < 50)
    if attempted:
        candidate = choose(v, p, n, u)
        if candidate is not None:
            rad = np.deg2rad(candidate)
            other = extend(t.e[0] * np.cos(rad) + t.e[1] * np.sin(rad))
            if other.st.sum() > first:
                t, angle = other, float(candidate)
    before_patch = int(t.st.sum())
    patch_attempted = bool(patch_on_stall and before_patch < 50)
    supported = 0
    accepted = False
    if patch_attempted:
        from patch_restart import initialize

        other = Tr(v, p, n, u, 160, 190)
        supported = initialize(other, x, row, col)
        if supported:
            grow(other, rounds, log=0)
            if other.st.sum() >= 50:
                t = other
                accepted = True
    meta = dict(
        patch_attempted=patch_attempted,
        patch_supported=supported,
        patch_accepted=accepted,
        cells_before_patch=before_patch,
        seed=p.tolist(),
        normal=n.tolist(),
        up=u.tolist(),
        mean_offset=offset,
        scroll=scroll,
        volume=vid,
        row=row,
        col=col,
        rounds=rounds,
        initial_cells=first,
        rotation_attempted=attempted,
        rotation=angle,
        final_cells=int(t.st.sum()),
        failed=bool(t.st.sum() < 50),
    )
    return dict(X=t.X.astype("f4"), st=t.st, nw=t.nw, p=p, metadata=json.dumps(meta))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mesh", type=Path)
    cli.add_argument("row", type=int)
    cli.add_argument("col", type=int)
    cli.add_argument("scroll")
    cli.add_argument("volume_id")
    cli.add_argument("output", type=Path)
    cli.add_argument("--rounds", type=int, default=100)
    cli.add_argument("--rotate-on-stall", action="store_true")
    cli.add_argument(
        "--patch-on-stall",
        action="store_true",
        help="Experimental restart from a known 5x5 mesh at 20 voxel spacing",
    )
    a = cli.parse_args()
    if a.output.exists() or a.output.suffix != ".npz":
        cli.error("Use a fresh NPZ output path")
    if a.rounds < 1:
        cli.error("Choose a positive round count")
    d = trace(
        load_grid(a.mesh),
        a.row,
        a.col,
        a.scroll,
        a.volume_id,
        a.rounds,
        a.rotate_on_stall,
        a.patch_on_stall,
    )
    with a.output.open("xb") as f:
        np.savez_compressed(f, **d)
    print(d["metadata"])
