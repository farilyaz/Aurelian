"""Apply the unchanged patch initializer to all six original benchmark starts."""

import json
from pathlib import Path
import numpy as np
from rescue import Tr, volume, grow
from front import USE_RIDGE
from trace_seed import seed_frame
from patch_restart import initialize


def inputs(i):
    _, r, c, scroll, vid = json.loads(Path("benchmark/starts.json").read_text())[i]
    return (
        np.load(f"references/{i}.npz")["X"].astype(float),
        r + 31,
        c + 36,
        scroll,
        vid,
    )


def run(i):
    dst = Path(f"patch_trials/site{i}.npz")
    if dst.exists():
        return
    ref, r, c, scroll, vid = inputs(i)
    p, n, u, _ = seed_frame(ref, r, c)
    print(i, scroll, "starting", flush=True)
    t = Tr(volume(scroll, vid), p, n, u, 160, 190)
    initial = initialize(t, ref, r, c)
    print(i, "supported", initial, flush=True)
    if initial:
        grow(t, 100, log=20)
    tmp = dst.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, X=t.X.astype("f4"), initial=initial)
    tmp.replace(dst)
    print(i, scroll, "final", t.st.sum(), flush=True)


if __name__ == "__main__":
    if USE_RIDGE:
        raise ValueError("Use TRACE_RIDGE=0")
    Path("patch_trials").mkdir(exist_ok=True)
    for i in (0, 4, 2, 1, 5, 3):
        run(i)
