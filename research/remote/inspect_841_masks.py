"""Inspect small mask pyramids before choosing native PHerc0841 evaluation crops."""

import json
from pathlib import Path
import sys

import numpy as np

from ink_841_pilot import ROOT
from surface_ablation import HttpReader, array, checked_read


def main():
    if sys.platform != "linux":
        raise RuntimeError("inspect remote arrays on Linux")
    rd = HttpReader(32 * 2**20)
    out = {}
    for name in ("w00_validation_mask_v2.zarr", "w00_supervision_mask_v2.zarr"):
        arr = array(rd, ROOT + name + "/5/")
        if arr.shape[0] != 65 or np.prod(arr.shape) > 32 * 2**20:
            raise ValueError("unexpected inspection size")
        values = np.zeros(arr.shape, bool)
        missing, present = [], 0
        for y in range(0, arr.shape[1], 128):
            for x in range(0, arr.shape[2], 128):
                end_y, end_x = min(y+128, arr.shape[1]), min(x+128, arr.shape[2])
                try:
                    block = checked_read(arr, (0, y, x), (65, end_y, end_x))
                except ValueError as error:
                    if "missing chunk" not in str(error):
                        raise
                    missing.append([y, x])
                    continue
                values[:, y:end_y, x:end_x] = block > 0
                present += 1
        counts = values.sum((1, 2))
        sites = np.argwhere(values[32])
        out[name] = dict(shape=list(arr.shape), present_chunks=present, unavailable_origins_yx=missing,
            nonzero_per_plane=counts.tolist(),
            center_bbox_yx=[sites.min(0).tolist(), (sites.max(0)+1).tolist()] if len(sites) else None,
            preview_center_sites=sites[::max(1, len(sites)//16)][:16].tolist())
    Path("aurelian-841-mask-inspection.json").write_text(json.dumps(dict(source=ROOT, masks=out, bytes=rd.used), indent=2)+"\n")
    print("MASK_INSPECTION_DONE", {k: (v["nonzero_per_plane"][32], v["center_bbox_yx"]) for k,v in out.items()}, rd.used)


if __name__ == "__main__":
    main()
