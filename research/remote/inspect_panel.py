"""Post-run CPU verification. Reads bounded probe data only on the remote mount."""

import argparse, hashlib, itertools, json, sys
from pathlib import Path
import numpy as np
import zarr
from five import panel, verify


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inspect(src, out, r):
    hashes = {}
    ranges = [
        range(a // d, (b - 1) // d + 1)
        for (a, b), d in zip(r["read_bounds"], src.chunks)
    ]
    for idx in itertools.product(*ranges):
        key = src._chunk_key(idx)
        payload = src.chunk_store[key]
        if len(payload) != np.prod(src.chunks):
            raise ValueError("expected uncompressed uint8 chunks")
        hashes[key] = digest(payload)
    a = src[tuple(slice(*axis) for axis in r["roi"])]
    p = out[:]
    if (
        p.dtype != np.float32
        or p.shape != a.shape
        or not np.isfinite(p).all()
        or p.min() < -1e-6
        or p.max() > 1 + 1e-6
    ):
        raise ValueError("bad probabilities")
    return dict(
        scroll=r["scroll"],
        input_hashes=hashes,
        roi_sha256=digest(a.tobytes()),
        probability_sha256=digest(p.tobytes()),
        nonzero_fraction=float(np.count_nonzero(a) / a.size),
        ct_std=float(a.std()),
        probability_percentiles=np.percentile(p, [0, 5, 50, 95, 100]).tolist(),
        constant=bool(np.ptp(a) == 0 or np.ptp(p) == 0),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for label in ("mount", "checkpoint", "out"):
        cli.add_argument(label, type=Path)
    a = cli.parse_args()
    if sys.platform != "linux":
        cli.error("remote Linux CPU only")
    spec = panel("probe")
    result = verify(spec, a.out, a.checkpoint)
    rows = []
    for r in spec["regions"]:
        src = a.mount / r["source"].split(".amazonaws.com/")[1].removesuffix("/.zarray")
        if digest((src / ".zarray").read_bytes()) != r["metadata_sha256"]:
            raise ValueError("changed source")
        rows.append(
            inspect(
                zarr.open_array(str(src), mode="r"),
                zarr.open_array(str(a.out / (r["scroll"] + ".zarr")), mode="r"),
                r,
            )
        )
    print(json.dumps(dict(panel=result, probes=rows), indent=2))
    if any(q["constant"] for q in rows):
        sys.exit(2)
