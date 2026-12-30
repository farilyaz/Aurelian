"""Render a registered CT texture through two local UV charts at one scale."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from flatten import chart, measure


def raster(uv, intensity, origin, scale, shape):
    xy = (uv - origin) / scale + 3
    image = np.full(shape, np.nan)
    overlap = np.zeros(shape, bool)
    for sl in ((np.s_[:-1, :-1], np.s_[:-1, 1:], np.s_[1:, :-1]), (np.s_[1:, 1:], np.s_[1:, :-1], np.s_[:-1, 1:])):
        tri = np.stack([xy[s] for s in sl], -2).reshape(-1, 3, 2)
        value = np.stack([intensity[s] for s in sl], -1).reshape(-1, 3)
        good = np.isfinite(tri).all((1, 2)) & np.isfinite(value).all(1)
        for (a, b, c), v in zip(tri[good], value[good]):
            u, w = b - a, c - a
            det = u[0] * w[1] - u[1] * w[0]
            if det <= 1e-9:
                continue
            xmin, ymin = np.floor(np.minimum.reduce((a, b, c))).astype(int)
            xmax, ymax = np.ceil(np.maximum.reduce((a, b, c))).astype(int)
            ys, xs = np.mgrid[ymin:ymax + 1, xmin:xmax + 1]
            v0, v1 = xs - a[0], ys - a[1]
            s = (v0 * w[1] - v1 * w[0]) / det
            t = (u[0] * v1 - u[1] * v0) / det
            inside = (s >= -1e-7) & (t >= -1e-7) & (s + t <= 1 + 1e-7)
            Y, X = ys[inside], xs[inside]
            result = (v[0] + s * (v[1] - v[0]) + t * (v[2] - v[0]))[inside]
            prior = image[Y, X]
            overlap[Y, X] |= np.isfinite(prior) & (abs(prior - result) > 1e-4)
            image[Y, X] = result
    image[overlap] = np.nan
    return image, int(overlap.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("registered", type=Path, help="NPZ arrays X (ZYX grid) and gray (same grid)")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with np.load(a.registered, allow_pickle=False) as d:
        grid, gray = d["X"].astype(float), d["gray"].astype(float)
    if grid.shape != (*gray.shape, 3) or gray.ndim != 2:
        raise ValueError("texture and vertex grid must align")
    uv, uniform, links, length = chart(grid)
    scale = float(np.median(length) / 2)
    origin = np.minimum(np.nanmin(uv, (0, 1)), np.nanmin(uniform, (0, 1)))
    end = np.maximum(np.nanmax(uv, (0, 1)), np.nanmax(uniform, (0, 1)))
    w, h = np.ceil((end - origin) / scale).astype(int) + 7
    if max(w, h) > 1024:
        raise ValueError("use a smaller registered patch")
    lo, hi = np.nanpercentile(gray, [3, 97])
    board = Image.new("RGB", (2 * int(w) + 45, int(h) + 75), "#eae7df")
    draw = ImageDraw.Draw(board)
    draw.text((12, 10), "Aurelian | Same CT, different UV charts", fill="#103336", font_size=18)
    result = dict(voxels_per_pixel=scale, contrast=[float(lo), float(hi)])
    for title, coordinates, x in (("Uniform", uniform, 12), ("Intrinsic lengths", uv, int(w) + 27)):
        image, overlap = raster(coordinates, gray, origin, scale, (h, w))
        img = np.nan_to_num(np.clip((image - lo) / max(1, hi - lo), 0, 1), nan=0.9)
        board.paste(Image.fromarray(np.rint(img * 255).astype("u1")).convert("RGB"), (x, 48))
        draw.text((x, 34), title, fill="#103336")
        result[title] = measure(coordinates, grid, links, length)[0] | dict(conflicting_pixels=overlap)
    board.save(a.output)
    a.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
