"""Apply the saved surface texture and depth models to one 9×128×128 CT slab."""

import argparse
from pathlib import Path

import joblib
import numpy as np

from surface_ablation import scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("slab", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", type=Path, default=Path(__file__).with_name("models.joblib"))
    a = p.parse_args()
    raw = np.load(a.slab, allow_pickle=False)
    if raw.shape != (9, 128, 128) or raw.dtype != np.uint8:
        p.error("expected a uint8 NumPy slab with shape (9, 128, 128)")
    if raw.std() < 1:
        p.error("constant or empty CT")
    # Joblib is a pickle-based format. Only load weights from a trusted source.
    with a.out.open("xb") as out:
        np.savez_compressed(out, **scores(raw, joblib.load(a.weights)))


if __name__ == "__main__":
    main()
