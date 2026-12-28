"""Sample a small stack of CT values at each patch vertex. No image or text export."""

import sys, os, shutil
from pathlib import Path
import numpy as np

sys.path.insert(0, "upstream")
sys.path.insert(0, os.environ["DRIFT_SCRIPTS"])
from tools.switchbench_kit.geometry import load_tifxyz
from shard import SVol
from detector import unit


def normal(x):
    tangents = []
    for axis in (0, 1):
        d = np.diff(x, axis=axis)
        pad = [(0, 0)] * 3
        pad[axis] = (1, 0)
        a = np.pad(np.nan_to_num(d), pad)
        pad[axis] = (0, 1)
        tangents.append(a + np.pad(np.nan_to_num(d), pad))
    return unit(np.cross(*tangents))


if __name__ == "__main__":
    out = Path("profiles")
    out.mkdir(exist_ok=True)
    vol = SVol(
        "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        lvl=4,
        cap=480,
        n=8,
    )
    files = [
        p.parent
        for p in Path("patches").glob("*/z.tif")
        if not (out / (p.parent.name + ".npz")).exists()
    ]
    for i, d in enumerate(
        sorted(files, key=lambda p: np.nanmedian(load_tifxyz(p)[..., 2]))
    ):
        if shutil.disk_usage(".").free < 4 * 2**30:
            raise SystemExit("low disk")
        x = load_tifxyz(d)
        k = np.isfinite(x).all(-1)
        n = normal(x)[k]
        points = x[k] / 4
        tiles = (points // 128).astype(int)
        keys = tiles[:, 2] * 10000 + tiles[:, 1] * 100 + tiles[:, 0]
        order = np.argsort(keys)
        v = np.empty((len(order), 17), "f4")
        for ids in np.split(order, np.flatnonzero(np.diff(keys[order])) + 1):
            pts = points[ids, None, :] + n[ids, None] * np.arange(-8, 9)[None, :, None]
            v[ids] = vol.sample(pts[..., ::-1])
        tmp = out / (d.name + ".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, ct=np.rint(v).astype("u1"))
        tmp.replace(tmp.with_suffix(".npz"))
        print(i + 1, len(files), d.name, int(v.mean()), vol.bytes // 10**6, flush=True)
