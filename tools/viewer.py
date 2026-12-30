"""Inspect CT sections and record review decisions from the command line."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from assisted import propagate


def votes(path, shape):
    data = {}
    if path:
        with path.open() as f:
            for row in csv.DictReader(f):
                y, x, vote = (int(row[k]) for k in ("row", "col", "vote"))
                if not (0 <= y < shape[0] and 0 <= x < shape[1] and vote in (-1, 1)) or (y, x) in data:
                    raise ValueError("invalid or duplicate vote")
                data[y, x] = vote
    return data


def intersections(vertices, removed, center):
    for axis in (0, 1):
        x = (vertices - center).swapaxes(0, axis)
        mask = removed.swapaxes(0, axis)
        a, b = x[:-1], x[1:]
        valid = np.isfinite(a).all(-1) & np.isfinite(b).all(-1)
        hits = valid & ((a[..., 0] > 0) != (b[..., 0] > 0))
        u, v = a[hits], b[hits]
        cut = u - (v - u) * (u[:, :1] / (v[:, :1] - u[:, :1]))
        yield from zip(cut[:, 1:], (mask[:-1] | mask[1:])[hits])


def panel(vertices, stack, data, out, overlay):
    mark = np.zeros(vertices.shape[:2], dtype="i1")
    for cell, value in data.items():
        mark[cell] = value
    if (mark.any() and not np.isfinite(vertices[mark != 0]).all()):
        raise ValueError("vote lies on an invalid vertex")
    removable = (propagate(vertices, mark) > 0.25) if data else np.zeros_like(mark, bool)
    ct, offsets, center = (stack[k] for k in ("ct", "offsets", "center"))
    if ct.ndim != 3 or len(ct) != len(offsets) or not len(ct):
        raise ValueError("invalid CT stack")
    h, w = ct.shape[1:]
    lo, hi = np.percentile(ct, [1, 99])
    canvas = Image.new("RGB", (3 * w + 40, ((len(ct) + 2) // 3) * (h + 30) + 57), "#efede5")
    p = ImageDraw.Draw(canvas)
    p.text((12, 12), "Aurelian | Axial review", fill="#103336", font_size=21)
    p.text((12, 37), "Cyan: retained geometry   Amber: proposed exclusion   Cross: selected vertex", fill="#103336")
    for i, (frame, depth) in enumerate(zip(ct, offsets)):
        gray = np.clip((frame.astype(float) - lo) * 255 / max(hi - lo, 1), 0, 255).astype("u1")
        im = Image.fromarray(gray).convert("RGB")
        draw = ImageDraw.Draw(im)
        if overlay:
            for (y, x), bad in intersections(vertices, removable, center + [depth, 0, 0]):
                yy, xx = y + h // 2, x + w // 2
                if 0 <= xx < w and 0 <= yy < h:
                    draw.ellipse((xx - 2, yy - 2, xx + 2, yy + 2), fill="#ffb754" if bad else "#2edcdb")
        if depth == 0:
            draw.line((w // 2 - 6, h // 2, w // 2 + 6, h // 2), fill="white")
            draw.line((w // 2, h // 2 - 6, w // 2, h // 2 + 6), fill="white")
        x, y = 10 + (i % 3) * (w + 10), 56 + (i // 3) * (h + 30)
        canvas.paste(im, (x, y))
        p.text((x, y + h + 4), f"z = {center[0] + depth}  |  offset {depth:+}", fill="#103336")
    canvas.save(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("stack", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    render = sub.add_parser("render")
    render.add_argument("region", type=int)
    render.add_argument("png", type=Path)
    render.add_argument("--votes", type=Path)
    render.add_argument("--raw", action="store_true")
    record = sub.add_parser("vote")
    record.add_argument("region", type=int)
    record.add_argument("decision", choices=("keep", "reject", "abstain"))
    record.add_argument("csv", type=Path)
    record.add_argument("--votes", type=Path)
    a = parser.parse_args()
    with np.load(a.mesh, allow_pickle=False) as data:
        vertices = data["X"]
    paths = sorted(a.stack.glob("*.npz"))
    if not paths:
        parser.error("no saved CT sections")
    if a.action == "list":
        for i, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as stack:
                print(i, *stack["cell"], *stack["center"])
        return
    if not 0 <= a.region < len(paths):
        parser.error("region is outside the saved stack list")
    with np.load(paths[a.region], allow_pickle=False) as stack:
        cell = tuple(int(v) for v in stack["cell"])
        if not np.array_equal(np.rint(vertices[cell]), stack["center"]):
            parser.error("mesh and CT stack do not match")
        marks = votes(a.votes, vertices.shape[:2])
        if a.action == "render":
            panel(vertices, stack, marks, a.png, not a.raw)
            return
        if a.decision == "abstain":
            marks.pop(cell, None)
        else:
            marks[cell] = -1 if a.decision == "keep" else 1
        with a.csv.open("x", newline="") as f:
            out = csv.writer(f)
            out.writerow(("row", "col", "vote"))
            out.writerows((*cell, vote) for cell, vote in sorted(marks.items()))


if __name__ == "__main__":
    main()
