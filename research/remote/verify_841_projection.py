"""Compare supplied projection pixels with native CT at fixed known coordinates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from ink_841_pilot import ROOT
from surface_ablation import HttpReader, array, checked_read

ORIGINS = ((11776, 10240), (9728, 13312), (7168, 13824))


def metrics(a, b):
    delta = np.abs(a.astype(float)-b.astype(float))
    return dict(mean_absolute_error=float(delta.mean()), median_absolute_error=float(np.median(delta)),
                maximum_absolute_error=float(delta.max()), exact_fraction=float((delta == 0).mean()),
                correlation=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if sys.platform != "linux":
        p.error("read CT on remote Linux only")
    a.out.mkdir(exist_ok=False)
    rd = HttpReader(64*2**20)
    ct = array(rd, ROOT+"w00.zarr/0/")
    projection = array(rd, ROOT+"w00_max_22_42.zarr/0/")
    if ct.shape != projection.shape or ct.shape[0] != 65:
        raise ValueError("native grids differ")
    rows = []
    board = Image.new("RGB", (1060, 60+290*len(ORIGINS)), "#f4f0e5")
    draw = ImageDraw.Draw(board)
    for i,t in enumerate(("CT plane 32", "CT max [22,42)", "Supplied projection", "Absolute difference")):
        draw.text((10+263*i, 12), t, fill="#153d40", font_size=16)
    for i,(y,x) in enumerate(ORIGINS):
        raw = checked_read(ct, (22,y,x), (43,y+256,x+256))
        supplied = checked_read(projection, (32,y,x), (33,y+256,x+256))[0]
        exclusive, inclusive = raw[:20].max(0), raw.max(0)
        row = dict(origin_yx=[y,x], shape=[256,256], supplied_plane=32,
                   native_slab_sha256=sha256(raw.tobytes()).hexdigest(),
                   supplied_sha256=sha256(supplied.tobytes()).hexdigest(),
                   exclusive_range_22_42=metrics(exclusive,supplied),
                   inclusive_range_22_42=metrics(inclusive,supplied))
        rows.append(row)
        values = (raw[10],exclusive,supplied,np.abs(exclusive.astype(float)-supplied.astype(float)))
        for col,im in enumerate(values):
            board.paste(Image.fromarray(np.clip(im,0,255).astype("u1")).convert("RGB"), (10+263*col,45+290*i))
        draw.text((12,304+290*i), f"native y,x={y},{x} | identical pixel coordinates and 0-255 scale", fill="#153d40", font_size=14)
        print("PROJECTION_CROP", row, flush=True)
    board.save(a.out/"comparison.png")
    result = dict(ct_source=ROOT+"w00.zarr/0/", projection_source=ROOT+"w00_max_22_42.zarr/0/",
                  crops=rows, bytes=rd.used,
                  scope="numerical render consistency at three fixed locations; does not verify all ink labels or physical scan metadata")
    (a.out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    print("PROJECTION_CHECK_COMPLETE",flush=True)


if __name__ == "__main__":
    main()
