"""Reproduce paired filter scores using saved meshes and fixed reference offsets."""

from pathlib import Path
import numpy as np
from papyrusdrift import keep

HERE = Path(__file__).resolve().parent


def counts(s, mask):
    d = np.abs(s[mask])
    return np.array(
        [
            len(d),
            np.isfinite(d).sum(),
            (d < 3).sum(),
            ((d > 8) & np.isfinite(d)).sum(),
            (~np.isfinite(d)).sum(),
        ]
    )


def compare(x, s, budget):
    base = np.isfinite(x).all(-1)
    selected = keep(x, budget=budget)
    y, w = np.indices(base.shape)
    radius = (y - y.shape[0] // 2) ** 2 + (w - w.shape[1] // 2) ** 2
    ids = np.flatnonzero(base)
    order = ids[np.argsort(radius.flat[ids], kind="stable")]
    control = np.zeros_like(base)
    control.flat[order[: selected.sum()]] = True
    return np.stack([counts(s, k) for k in [base, selected, control]])
