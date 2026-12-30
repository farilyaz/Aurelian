"""Turnkey sheet-switch detector: point it at a tifxyz mesh and get alarms.

Usage:
  python switchbench/predict.py MESH_DIR [--model model_geo.joblib] [--out alarms.json]
  python switchbench/predict.py MESH_DIR --model model_ct.joblib --ct profiles.npz

MESH_DIR holds x.tif, y.tif, z.tif (and optional mask.tif) — one vertex every
20 voxels, the same tifxyz convention the benchmark uses. The geometry model
(`model_geo.joblib`) needs only the mesh and runs offline. The CT model
(`model_ct.joblib`) additionally needs `--ct profiles.npz`, the 17-tap CT
intensity profile sampled along each valid vertex's normal, with the same row
order as the valid vertices in row-major order.

The models were fitted on the SwitchBench-natural v0 corpus (PHercParis4).
Cross-scroll generalization is untested; treat the alarms as review
candidates, not ground truth. The default cut is the frozen threshold
(0.74 geometry, 0.7 CT); the tuned peak selection is `--sigma 0.8 --footprint 3`.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import tifffile

from detector import alarms, features


def load_mesh(path):
    path = Path(path)
    x = tifffile.imread(path / "x.tif").astype(np.float64)
    y = tifffile.imread(path / "y.tif").astype(np.float64)
    z = tifffile.imread(path / "z.tif").astype(np.float64)
    P = np.stack([x, y, z], -1)
    bad = (x == -1) | (y == -1) | (z == -1) | ~np.isfinite(P).all(-1) | ((x <= 0) & (y <= 0) & (z <= 0))
    m = path / "mask.tif"
    if m.exists():
        mk = tifffile.imread(m)
        if mk.ndim == 3:
            mk = mk[..., 0]
        if mk.shape == x.shape:
            bad |= mk == 0
        elif mk.shape[0] % x.shape[0] == 0 and mk.shape[1] % x.shape[1] == 0:
            k0, k1 = mk.shape[0] // x.shape[0], mk.shape[1] // x.shape[1]
            bad |= mk[::k0, ::k1] == 0
    P[bad] = np.nan
    return P


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mesh", help="tifxyz directory with x.tif, y.tif, z.tif")
    p.add_argument("--model", default=str(Path(__file__).with_name("model_geo.joblib")),
                   help="fitted detector (default model_geo.joblib)")
    p.add_argument("--ct", help="optional 17-tap CT profiles .npz (N_valid x 17) for the CT model")
    p.add_argument("--cut", type=float, default=None, help="score threshold (default: frozen cut)")
    p.add_argument("--sigma", type=float, default=1.15)
    p.add_argument("--footprint", type=int, default=5)
    p.add_argument("--out", default="alarms.json")
    a = p.parse_args()

    X = load_mesh(a.mesh)
    f, _ = features(X)
    if a.ct is not None:
        from ct_features import profile_cues
        c = profile_cues(X, np.load(a.ct)["ct"])
        f = np.column_stack([f, c])
    clf = joblib.load(a.model)
    scores = clf.predict_proba(f)[:, 1]
    cut = a.cut if a.cut is not None else (0.7 if a.ct is not None else 0.74)
    pts = alarms(X, scores, cut, sigma=a.sigma, footprint=a.footprint)
    with open(a.out, "w") as fh:
        json.dump({Path(a.mesh).name: pts}, fh)
    n_valid = int(np.isfinite(X).all(-1).sum())
    print(f"{n_valid} valid vertices, {len(pts)} alarms at cut {cut} -> {a.out}")


if __name__ == "__main__":
    main()
