"""Stage training or forward-only test surface slabs on remote Linux."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from surface_ablation import HttpReader, crops

PARIS_TRAIN = ("phercparis4-w02", "phercparis4-w03", "phercparis4-w05", "phercparis4-w06")
PHERC1667_TEST = ("pherc1667-w013", "pherc1667-w018", "pherc1667-w023", "pherc1667-w028")


def save(out, names, split, count):
    out.mkdir(exist_ok=False)
    index = Path("papyrus-label-aliases.json")
    rd = HttpReader(2 * 2**30, index if index.is_file() else None)
    manifest = []
    for name in names:
        for i, (raw, mask, ink, m) in enumerate(crops(rd, name, split, count, [])):
            file = f"{name}-{i:02}.npz"
            np.savez_compressed(out / file, raw=raw, known=mask, label=ink, metadata=json.dumps(m))
            manifest.append(dict(m, file=file, ink=int((ink & mask).sum()), blank=int((~ink & mask).sum())))
        selected = [r for r in manifest if r["segment"] == name]
        print(name, len(selected), sum(r["ink"] for r in selected), sum(r["blank"] for r in selected), rd.used, flush=True)
        (out / "partial.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("STAGING_DONE", len(manifest), rd.used, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("train", "test"))
    p.add_argument("out", type=Path)
    p.add_argument("--crops", type=int, choices=(6, 12, 24), default=6)
    a = p.parse_args()
    if sys.platform != "linux":
        p.error("fetch on the remote Linux host only")
    save(a.out, PARIS_TRAIN if a.split == "train" else PHERC1667_TEST, a.split, a.crops)
