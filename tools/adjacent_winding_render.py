"""Render the same level-3 CT surface plane before and after the join check."""

from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
import sys
from urllib.error import HTTPError

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from adjacent_winding import ROOT, SEGMENTS, triangle_dist_grid, get, mesh
from winding_review import combined_scores


def atlas(segment, variant):
    suffix = "-t2" if variant == "t2" else ""
    url = (
        ROOT
        + segment
        + f"/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407{suffix}.zarr/3/"
    )
    zarray = json.loads(get(url + ".zarray", 16384))
    if (
        zarray["chunks"] != [28, 128, 128]
        or zarray["dtype"] != "|u1"
        or zarray["compressor"] is not None
        or zarray["filters"]
    ):
        raise ValueError("unsupported thumbnail metadata")
    h, w = zarray["shape"][1:]
    sep = zarray.get("dimension_separator", ".")
    frame = np.zeros((h, w), dtype=np.uint8)

    def fetch(idx):
        y, x = idx
        try:
            data = get(url + sep.join(map(str, (0, y, x))), 28 * 128 * 128)
        except HTTPError as exc:
            if exc.code == 404 and zarray["fill_value"] == 0:
                return y, x, np.zeros((128, 128), np.uint8), True
            raise
        return (
            y,
            x,
            np.frombuffer(data, dtype=np.uint8).reshape(28, 128, 128)[14],
            False,
        )

    missing = 0
    with ThreadPoolExecutor(12) as pool:
        for y, x, array, absent in pool.map(
            fetch, itertools.product(range((h + 127) // 128), range((w + 127) // 128))
        ):
            dest = frame[y * 128 : (y + 1) * 128, x * 128 : (x + 1) * 128]
            dest[:] = array[: dest.shape[0], : dest.shape[1]]
            missing += absent
    return frame, missing


def main():
    if sys.platform != "linux":
        raise SystemExit("remote Linux only")
    out = Path(sys.argv[1])
    result = json.loads((out / "result.json").read_text())
    variant = result.get("variant", "plain")
    a, _ = mesh(SEGMENTS[0], variant)
    b, _ = mesh(SEGMENTS[1], variant)
    valid = np.isfinite(b).all(-1)
    dist = triangle_dist_grid(a, b)
    r, c = np.indices(valid.shape)
    spots = valid & (r % 16 == 0) & (c % 16 == 0)
    marks = (spots & (dist <= 4)).astype("i1") - (spots & (dist > 8))
    reject = valid & (
        combined_scores(b, marks, result.get("nominal_spacing", 20.0)) > 0.25
    )
    assert int((valid & ~reject).sum()) == result["after"]
    raw, missing = atlas(SEGMENTS[1], variant)
    rows, cols = np.indices(raw.shape, dtype=float)
    uv = [
        (rows + 0.5) * valid.shape[0] / raw.shape[0] - 0.5,
        (cols + 0.5) * valid.shape[1] / raw.shape[1] - 0.5,
    ]
    visible = map_coordinates(valid, uv, order=0, mode="nearest")
    removed = map_coordinates(reject, uv, order=0, mode="nearest")
    good = visible & (raw > 0)
    if good.sum() < 100:
        raise ValueError("insufficient rendered CT")
    lo, hi = np.percentile(raw[good], [4, 97])
    if hi <= lo:
        raise ValueError("constant render")
    intensity = np.clip((raw.astype(float) - lo) * 255 / (hi - lo), 0, 255).astype("u1")
    rgb = np.repeat(intensity[:, :, None], 3, axis=2)
    rgb[~good] = [226, 222, 214]
    after = rgb.copy()
    after[removed] = [117, 49, 65]
    board = Image.new("RGB", (1140, 530), "#efede6")
    draw = ImageDraw.Draw(board)
    draw.text(
        (24, 20),
        "PHerc0139 w046  |  same CT surface depth and contrast",
        fill="#172628",
    )
    for x, title, data in [
        (24, "Before  |  published surface render", rgb),
        (582, "After  |  proposed duplicate exclusions", after),
    ]:
        img = Image.fromarray(data)
        img.thumbnail((530, 420), Image.Resampling.LANCZOS)
        draw.text((x, 49), title, fill="#172628")
        board.paste(img, (x, 72))
    draw.text(
        (24, 496),
        "Burgundy shows omitted surface pixels. Geometry-derived marks are simulated. No corrected winding join is claimed.",
        fill="#172628",
    )
    board.save(out / "flattened-before-after.png")
    (out / "render.json").write_text(
        json.dumps(
            dict(
                pyramid_level=3,
                plane=14,
                missing_fill_chunks=missing,
                shared_contrast_endpoints=[lo, hi],
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
