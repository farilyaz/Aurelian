"""PHerc0139 transfer test using the prior twelve registered windows."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "scripts"))
from front import volume, Tr, start, grow, unit, USE_RIDGE
from scoregrid import score
from rescue import choose


def run(i):
    if USE_RIDGE:
        raise RuntimeError("This test requires TRACE_RIDGE=0")
    folder = ROOT / "ph139"
    target = folder / f"w{i:02d}.npz"
    if target.exists():
        return
    X = np.load(folder / f"inputs/{i}.npz")["X"].astype(float)
    p = X[35, 35]
    a, b = [np.nanmean(g, (0, 1)) for g in np.gradient(X[32:39, 32:39], axis=(0, 1))]
    n = unit(np.cross(a, b))
    if not np.isfinite(np.r_[p, n, a]).all():
        raise ValueError("Invalid center " + str(i))
    V = volume("PHerc0139", "20250728140407")

    def trace(up):
        t = Tr(V, p, n, up, 160, 190)
        if start(t):
            grow(t, 80, log=0)
        return t

    t = trace(a)
    count = t.st.sum()
    angle = 0.0
    if count < 50:
        selected = choose(V, p, n, a)
        if selected is not None:
            angle = selected
            q = np.deg2rad(angle)
            t = trace(t.e[0] * np.cos(q) + t.e[1] * np.sin(q))
    x = t.X.astype("f4")
    s = (
        score(x.astype(float), t.st, X, 35, 35)[0]
        if t.st.sum() >= 50
        else np.full(t.st.shape, np.nan)
    )
    temp = target.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, X=x, S=s, original_cells=count, angle=angle)
    temp.replace(target)
    print(
        i,
        count,
        angle,
        t.st.sum(),
        np.isfinite(s).sum(),
        (abs(s) < 3).sum(),
        (abs(s) > 8).sum(),
        flush=True,
    )


if __name__ == "__main__":
    for i in map(int, sys.argv[1:]):
        run(i)
