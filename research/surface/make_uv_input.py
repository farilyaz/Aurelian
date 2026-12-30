"""Pair the registered PHerc0139 w041 raster with its dense 3D vertex coordinates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from register import NATIVE, locate
from transfer_native_http import HttpReader, mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tile", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with np.load(args.tile, allow_pickle=False) as data:
        raw = data["raw"]
        meta = json.loads(str(data["metadata"]))
    if meta["segment"] != "w041" or sha256(raw.tobytes()).hexdigest() != meta["raw_sha256"]:
        raise ValueError("expected an audited w041 slab")
    reg = json.loads(Path(__file__).with_name("native-final").joinpath("w041.json").read_text())
    if reg["passed"] is not True:
        raise ValueError("unverified w041 mesh")
    grid = mesh(HttpReader(128 * 2**20), reg["mesh"])
    y, x = np.indices(raw.shape[1:])
    xy, _, valid = locate(grid, np.column_stack((y.ravel() + meta["y"], x.ravel() + meta["x"])),
                          tuple(NATIVE["w041"]["inklabels_shape"][1:]))
    vertices = xy[:, ::-1].reshape(*y.shape, 3).copy()
    vertices[~valid.reshape(y.shape)] = np.nan
    with args.out.open("xb") as out:
        np.savez_compressed(out, X=vertices, gray=raw[4])


if __name__ == "__main__":
    main()
