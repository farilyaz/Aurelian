from pathlib import Path
import sys

sys.path.insert(0, "upstream")
from tools.switchbench_kit.geometry import load_tifxyz
from tools.switchbench_kit.corpus import read_corpus, scored_patch_ids
from detector import features
import numpy as np

Path("cache").mkdir(exist_ok=True)
v0 = set(
    scored_patch_ids(
        read_corpus(Path("upstream/results/switchbench_natural_v0_events.json"))
    )
)
for i, d in enumerate(
    sorted(
        [p for p in Path("patches").iterdir() if p.is_dir()],
        key=lambda p: (p.name not in v0, p.name),
    )
):
    out = Path("cache") / (d.name + ".npz")
    if out.exists():
        continue
    x = load_tifxyz(d)
    f, b = features(x)
    np.savez(out, f=f, b=b)
    if i % 20 == 0:
        print(i, x.shape, flush=True)
