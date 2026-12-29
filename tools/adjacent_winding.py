"""Bounded, geometry-only join check for the published Villa #3060 meshes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label
from scipy.spatial import cKDTree
import tifffile

from winding_review import combined_scores

ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/"
SEGMENTS = ("20260126000000-w045_2026012619", "20260325000000-w046_20260325")
PITCH_MM = 20 * 0.009362
SQUARE_MM = PITCH_MM**2


def get(url, limit=8 * 2**20):
    with urlopen(url, timeout=25) as response:
        b = response.read(limit + 1)
    if len(b) > limit:
        raise ValueError("file exceeds request limit")
    return b


def mesh(segment, variant="plain"):
    suffix = "-t2" if variant == "t2" else ""
    base = (
        ROOT
        + segment
        + "/mesh/"
        + segment.split("-")[0]
        + f"-on-20250728140407-9.362um{suffix}.tifxyz/"
    )
    urls = [base + a + ".tif" for a in "zyx"]
    with ThreadPoolExecutor(3) as pool:
        blobs = list(pool.map(get, urls))
    coords = np.stack([tifffile.imread(BytesIO(b)) for b in blobs], -1).astype(float)
    coords[(coords < 0).any(-1)] = np.nan
    return coords, {u: sha256(b).hexdigest() for u, b in zip(urls, blobs)}


def dist_grid(target, source):
    a = np.isfinite(target).all(-1)
    b = np.isfinite(source).all(-1)
    distance, index = cKDTree(target[a]).query(source[b])
    result = np.full(b.shape, np.inf)
    result[b] = distance
    return result, np.argwhere(a)[index], np.argwhere(b)


def triangle_dist_grid(target, source, cutoff=8.0):
    """Exact threshold classification against the kept triangles."""
    from geometry_check import triangles, dot

    t = triangles(target)
    centers = t.mean(1)
    radius = np.linalg.norm(t - centers[:, None, :], axis=-1).max()
    tree = cKDTree(centers)
    valid = np.isfinite(source).all(-1)
    points = source[valid]
    values = np.full(len(points), np.inf)
    for start in range(0, len(points), 4096):
        batch = points[start : start + 4096]
        pairs = tree.query_ball_point(batch, cutoff + radius, return_sorted=False)
        lengths = np.array([len(group) for group in pairs])
        index = np.repeat(np.arange(len(batch)), lengths)
        if not len(index):
            continue
        u, v, w = t[np.concatenate(pairs).astype(int)].transpose(1, 0, 2)
        p = batch[index]
        n = np.cross(v - u, w - u)
        norm = np.linalg.norm(n, axis=-1)
        inside = norm > 1e-8
        choices = []
        for a, b in [(u, v), (v, w), (w, u)]:
            edge = b - a
            direction = p - a
            inside &= dot(np.cross(edge, direction), n) >= 0
            alpha = np.clip(
                dot(direction, edge) / np.maximum(dot(edge, edge), 1e-12), 0, 1
            )
            choices.append(np.linalg.norm(direction - alpha[:, None] * edge, axis=-1))
        gap = abs(dot(p - u, n)) / np.maximum(norm, 1e-12)
        distances = np.minimum.reduce([np.where(inside, gap, np.inf), *choices])
        np.minimum.at(values[start : start + len(batch)], index, distances)
    result = np.full(valid.shape, np.inf)
    result[valid] = values
    return result


def align(target_uv, source_uv):
    # Spatial checkerboard splits nearby measurements together.
    train = ((source_uv // 24).sum(1) % 2) == 0
    design = np.column_stack((source_uv, np.ones(len(source_uv))))
    training = train.copy()
    for _ in range(4):
        if training.sum() < 50 or np.linalg.matrix_rank(design[training]) < 3:
            return {
                "passed": False,
                "reason": "insufficient non-collinear fit support",
            }, None
        matrix = np.linalg.lstsq(design[training], target_uv[training], rcond=None)[0]
        err = np.linalg.norm(design @ matrix - target_uv, axis=1)
        med = np.median(err[training])
        training = train & (err <= max(1.25, 2.5 * med))
    errors = err[~train]
    if len(errors) < 50:
        return {"passed": False, "reason": "insufficient held-out matches"}, None
    p50, p90 = np.percentile(errors, [50, 90])
    stretch = np.linalg.svd(matrix[:2], compute_uv=False)
    result = {
        "heldout_pairs": len(errors),
        "median_cells": float(p50),
        "p90_cells": float(p90),
        "singular_values": stretch.tolist(),
        "matrix": matrix.tolist(),
        "passed": bool(
            p50 <= 0.75
            and p90 <= 1.5
            and (stretch > 0.8).all()
            and (stretch < 1.25).all()
        ),
    }
    return result, matrix


def largest(mask):
    _, sizes = components(mask)
    return int(sizes.max(initial=0))


def components(mask):
    tags, n = label(mask, structure=np.ones((3, 3)))
    return tags, np.bincount(tags.ravel(), minlength=n + 1)[1:]


def panel(dist, valid, rejected, path, stats):
    height, width = valid.shape
    overlap = dist <= 4
    keep = valid & ~rejected
    image = Image.new("RGB", (850, 470), "#f1efe9")
    draw = ImageDraw.Draw(image)
    draw.text(
        (24, 20), "PHerc0139 w045 / w046  |  geometric join check", fill="#14252b"
    )
    draw.text(
        (24, 41),
        "Atlas coordinates: original w046 grid. Physical winding identity still needs CT review.",
        fill="#14252b",
    )
    for x, title, removed in [
        (24, "Before  |  nearest w045 match", np.zeros_like(valid)),
        (440, "After  |  proposed w046 exclusions", rejected),
    ]:
        rgb = np.full((height, width, 3), [224, 222, 215], dtype="u1")
        rgb[valid] = [24, 113, 107]
        rgb[overlap] = [239, 164, 64]
        rgb[removed] = [126, 62, 70]
        tile = Image.fromarray(rgb)
        tile.thumbnail((375, 328), Image.Resampling.NEAREST)
        draw.text((x, 78), title, fill="#14252b")
        image.paste(tile, (x, 104))
    draw.text(
        (24, 426),
        "Teal: >4 voxels from w045   Orange: <=4 voxels   Burgundy: proposed removal",
        fill="#14252b",
    )
    draw.text(
        (24, 447),
        f"Coincident w046 nodes {stats['before_pct']:.1f}% before, {stats['after_pct']:.1f}% after.  Retained nodes {keep.sum():,}.",
        fill="#14252b",
    )
    image.save(path)


def run(a, b, out, provenance, variant="plain"):
    spacing = 20.5 if variant == "t2" else 20.0
    square_mm = (spacing * 0.009362) ** 2
    valid = np.isfinite(b).all(-1)
    node_distances, uv_a, uv_b = dist_grid(a, b)
    distance = triangle_dist_grid(a, b)
    coincident = distance <= 4
    controlled = distance > 8
    # Proxy seed marks refer to duplicate geometry, not adjudicated sheet identity.
    r, c = np.indices(valid.shape)
    spots = valid & (r % 16 == 0) & (c % 16 == 0)
    votes = (spots & coincident).astype("i1") - (spots & controlled)
    rejected = valid & (combined_scores(b, votes, spacing) > 0.25)
    kept = valid & ~rejected
    pairs = node_distances[valid] <= 4
    transform, matrix = align(uv_a[pairs], uv_b[pairs])
    # If the same-sheet atlas is geometrically coherent, measure its union. A
    # successful UV fit alone never establishes that distinct windings are one sheet.
    union = {"status": "rejected by held-out UV consistency"}
    if transform["passed"]:
        a_uv = np.argwhere(np.isfinite(a).all(-1))
        b_uv = np.argwhere(valid)
        mapped = np.rint(np.column_stack((b_uv, np.ones(len(b_uv)))) @ matrix).astype(
            int
        )
        points = np.vstack((a_uv, mapped))
        lo, hi = points.min(0), points.max(0)
        if np.prod(hi - lo + 1) > 5_000_000:
            raise ValueError("atlas extent outside bound")
        shape = hi - lo + 1
        first = np.zeros(shape, bool)
        both = np.zeros(shape, bool)
        first[tuple((a_uv - lo).T)] = True
        both[tuple((points - lo).T)] = True
        candidate = first.copy()
        filtered = mapped[kept[tuple(b_uv.T)]]
        candidate[tuple((filtered - lo).T)] = True
        union = {
            "status": "geometry-only candidate, requires CT winding verification",
            "anchor_largest_mm2": largest(first) * square_mm,
            "uncorrected_union_largest_mm2": largest(both) * square_mm,
            "candidate_largest_mm2": largest(candidate) * square_mm,
        }
    reverse = triangle_dist_grid(b, a)
    result = dict(
        sources=provenance,
        variant=variant,
        nominal_spacing=spacing,
        anchor_valid=int(np.isfinite(a).all(-1).sum()),
        before=int(valid.sum()),
        after=int(kept.sum()),
        before_duplicates=int(coincident.sum()),
        after_duplicates=int((kept & coincident).sum()),
        before_pct=100 * float(coincident.sum() / valid.sum()),
        after_pct=100 * float((coincident & kept).sum() / max(1, kept.sum())),
        reverse_pct=100 * float((reverse <= 4).sum() / np.isfinite(a).all(-1).sum()),
        distance_metric="point to nearby valid triangles, exact for cutoffs at most 8 voxels",
        distinct_before=int((valid & controlled).sum()),
        distinct_after=int((kept & controlled).sum()),
        graph_marks={
            "duplicate": int((votes == 1).sum()),
            "distinct": int((votes == -1).sum()),
        },
        before_largest_grid_mm2=largest(valid) * square_mm,
        after_largest_grid_mm2=largest(kept) * square_mm,
        transform=transform,
        union=union,
    )
    panel(distance, valid, rejected, out / "before-after.png", result)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--variant", choices=["plain", "t2"], default="plain")
    args = cli.parse_args()
    if sys.platform != "linux":
        cli.error("run public mesh retrieval on remote Linux")
    args.out.mkdir()
    a, ha = mesh(SEGMENTS[0], args.variant)
    b, hb = mesh(SEGMENTS[1], args.variant)
    run(a, b, args.out, ha | hb, args.variant)


if __name__ == "__main__":
    main()
