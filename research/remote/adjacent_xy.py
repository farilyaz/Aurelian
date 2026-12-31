"""Render matched axial CT before and after the published w046 proposal."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from register import DOC, checked_read
from transfer_native_http import HttpReader, array

WINDOW = 384
PITCH_MM = 0.009362


def intersections(tris, z):
    lifted = tris[:, :, 0] > z
    tris = tris[lifted.any(1) & ~lifted.all(1)]
    nxt = np.roll(tris, -1, axis=1)
    crosses = (tris[:, :, 0] > z) != (nxt[:, :, 0] > z)
    a, b = tris[crosses], nxt[crosses]
    pos = (z - a[:, 0]) / (b[:, 0] - a[:, 0])
    return (a[:, 1:] + pos[:, None] * (b[:, 1:] - a[:, 1:])).reshape(-1, 2, 2)


def select(rejected, shape):
    for q in (25, 50, 75):
        z = round(float(np.percentile(rejected[:, 0], q)))
        local = rejected[np.abs(rejected[:, 0] - z) < 18, 1:]
        cells, count = np.unique((local // 160).astype(int), axis=0, return_counts=True)
        center = (cells[count.argmax()] * 160 + 80).astype(int)
        corner = np.clip(center - WINDOW // 2, 0, np.asarray(shape[1:]) - WINDOW)
        yield z, corner


def tile(ct, segments, corner, contrast):
    lo, hi = contrast
    gray = np.clip((ct.astype(float) - lo) * 255 / (hi - lo), 0, 255).astype("u1")
    im = Image.fromarray(gray).convert("RGB")
    draw = ImageDraw.Draw(im, "RGBA")
    counts = []
    for paths, color in segments:
        local = paths - corner
        within = ((local >= 0) & (local < WINDOW)).all(2).any(1)
        for line in local[within, :, ::-1]:
            draw.line([tuple(p) for p in line], fill=color, width=3)
        counts.append(int(within.sum()))
    draw.line((16, WINDOW - 23, 16 + round(0.5 / PITCH_MM), WINDOW - 23), fill="white", width=3)
    draw.text((16, WINDOW - 41), "0.5 mm", fill="white")
    return im, counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("published_case", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if sys.platform != "linux":
        p.error("render on a remote Linux host")
    from adjacent_winding import SEGMENTS, mesh, triangle_dist_grid
    from geometry_check import triangles
    from winding_review import combined_scores

    before = json.loads(args.published_case.read_text())
    a, ha = mesh(SEGMENTS[0], "t2")
    b, hb = mesh(SEGMENTS[1], "t2")
    if ha | hb != before["sources"]:
        raise ValueError("mesh sources differ from the published case")
    valid = np.isfinite(b).all(-1)
    dist = triangle_dist_grid(a, b)
    y, x = np.indices(valid.shape)
    seeds = valid & (y % 16 == 0) & (x % 16 == 0)
    votes = (seeds & (dist <= 4)).astype("i1") - (seeds & (dist > 8))
    reject = valid & (combined_scores(b, votes, before["nominal_spacing"]) > 0.25)
    if int((valid & ~reject).sum()) != before["after"]:
        raise ValueError("mask changes the published retained count")
    candidate = b.copy()
    candidate[reject] = np.nan
    meshes = [triangles(g) for g in (a, b, candidate)]
    rd = HttpReader(2**30)
    raw_url = DOC["s3"] + DOC["raw"] + "0/"
    raw = array(rd, raw_url)
    frames = []
    for z, corner in select(b[reject], raw.shape):
        lo = [z, *corner.tolist()]
        hi = [z + 1, *(corner + WINDOW).tolist()]
        frame = checked_read(raw, lo, hi)[0]
        if frame.dtype != np.uint8 or frame.std() < 1:
            raise ValueError("unexpected CT pixels")
        frames.append((z, corner, frame))
    values = np.concatenate([ct[ct > 0] for _, _, ct in frames])
    contrast = np.percentile(values, [4, 97])
    board = Image.new("RGB", (840, 3 * (WINDOW + 31) + 95), "#f0eee7")
    draw = ImageDraw.Draw(board)
    draw.text((20, 15), "PHerc0139 w045 / w046 | Matched axial CT", fill="#123638")
    draw.text((20, 36), "Cyan: w045 anchor   Amber: w046   Shared contrast across all slices", fill="#123638")
    draw.text((20, 60), "Before: original meshes", fill="#123638")
    draw.text((436, 60), "After: proposed w046 exclusions", fill="#123638")
    details = []
    for i, (z, corner, ct) in enumerate(frames):
        ta, tb, tc = [intersections(t, z) for t in meshes]
        anchor = (ta, (48, 225, 229, 220))
        left, pre = tile(ct, [anchor, (tb, (255, 182, 56, 228))], corner, contrast)
        right, post = tile(ct, [anchor, (tc, (255, 182, 56, 228))], corner, contrast)
        y = 84 + i * (WINDOW + 31)
        board.paste(left, (20, y))
        board.paste(right, (436, y))
        draw.text((20, y + WINDOW + 5), f"z = {z}  |  Raw XY voxel coordinates", fill="#123638")
        details.append(dict(z=z, origin_yx=corner.tolist(), shape_yx=list(ct.shape),
                            raw_sha256=sha256(ct.tobytes()).hexdigest(), segments_before=pre, segments_after=post))
    args.out.mkdir(exist_ok=False)
    board.save(args.out / "adjacent-axial-ct.png")
    (args.out / "adjacent-axial-ct.json").write_text(json.dumps(dict(
        source=raw_url, spacing_mm=PITCH_MM, contrast=contrast.tolist(), slices=details,
        selection="25th, 50th and 75th percentiles of rejected-node z. Center on the most occupied 160-voxel XY bin within 18 slices.",
        mask_retained_nodes=before["after"], source_bytes=rd.used,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
