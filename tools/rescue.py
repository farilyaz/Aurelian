"""Rescue a stalled front by rotating the initial stencil around the same normal."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "scripts"))
from front import start, grow, Tr, volume
from scoregrid import score

__all__ = ["start", "grow", "Tr", "volume", "score", "choose"]


def choose(V, p, n, u):
    # Compare only local support. No reference positions after the seed.
    t0 = Tr(V, p, n, u, 160, 190)
    best = None
    for angle in np.arange(0, 90, 7.5):
        a = np.deg2rad(angle)
        t = Tr(V, p, n, t0.e[0] * np.cos(a) + t0.e[1] * np.sin(a), 160, 190)
        if not start(t):
            continue
        grow(t, 8, log=0)
        key = (int(t.st.sum()), -angle)
        if best is None or key > best:
            best = key
    if best is None or best[0] < 20:
        return None
    return -best[1]
