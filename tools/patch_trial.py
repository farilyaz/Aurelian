"""Replay the two known stalls. Keep these exploratory runs separate."""

from pathlib import Path
import numpy as np
from rescue import Tr, volume, grow, score
from trace_seed import seed_frame
from patch_restart import initialize
from front import USE_RIDGE


def run(name):
    dst = Path("patch_trials") / (name + ".npz")
    dst.parent.mkdir(exist_ok=True)
    if dst.exists():
        return
    if name == "g0":
        d = np.load("seed_replay/input0.npz")
        x, r, c = d["ref"], int(d["y"]), int(d["w"])
        scroll, vid, rounds = str(d["scroll"]), str(d["vid"]), 100
        p, n, u, _ = seed_frame(x, r, c)
    else:
        x = np.load("ph139/inputs/10.npz")["X"].astype(float)
        r = c = 35
        scroll, vid, rounds = "PHerc0139", "20250728140407", 80
        p = x[r, c]
        u, b = [
            np.nanmean(g, (0, 1)) for g in np.gradient(x[32:39, 32:39], axis=(0, 1))
        ]
        n = np.cross(u, b)
        n /= np.linalg.norm(n)
    t = Tr(volume(scroll, vid), p, n, u, 160, 190)
    count = initialize(t, x, r, c)
    print(name, "supported start", count, flush=True)
    if count:
        grow(t, rounds, log=0)
    X = t.X.astype("f4")
    S = (
        score(X.astype(float), t.st, x.astype(float), r, c)[0]
        if t.st.sum() >= 50
        else np.full(t.st.shape, np.nan)
    )
    # Exclude both the 5x5 start and the wider 7x7 tangent neighborhood.
    S[77:84, 92:99] = np.nan
    print(
        name,
        "grown, scored, near, far",
        int(t.st.sum()),
        np.isfinite(S).sum(),
        (abs(S) < 3).sum(),
        (abs(S) > 8).sum(),
        flush=True,
    )
    with dst.open("xb") as f:
        np.savez_compressed(f, X=X, S=S, initial=count)


if __name__ == "__main__":
    if USE_RIDGE:
        raise ValueError("Use TRACE_RIDGE=0")
    for name in ("g0", "w031"):
        run(name)
