"""Report detector runtime on a tifxyz mesh (features -> predict -> alarms).

Usage: python switchbench/timing.py MESH_DIR [--model switchbench/model_geo.joblib]

Prints wall time for geometry features, model prediction and peak selection.
The geometry features are the dominant cost and scale linearly with the number
of valid vertices; they were written to avoid redundant normal computations.
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np

from detector import alarms, features
from predict import load_mesh


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mesh")
    p.add_argument("--model", default=str(Path(__file__).with_name("model_geo.joblib")))
    p.add_argument("--cut", type=float, default=0.74)
    a = p.parse_args()

    X = load_mesh(a.mesh)
    n = int(np.isfinite(X).all(-1).sum())
    t = time.time(); f, _ = features(X); t_feat = time.time() - t
    clf = joblib.load(a.model)
    t = time.time(); scores = clf.predict_proba(f)[:, 1]; t_pred = time.time() - t
    t = time.time(); pts = alarms(X, scores, a.cut); t_alarm = time.time() - t
    print(f"vertices={n}  features={t_feat:.3f}s  predict={t_pred:.3f}s  "
          f"peaks={t_alarm:.3f}s  alarms={len(pts)}")


if __name__ == "__main__":
    main()
