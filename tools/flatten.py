"""Fit a local UV chart to tifxyz edge lengths and report stretch and face flips."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve


def chart(grid):
    h, w, _ = grid.shape
    ids = np.arange(h * w).reshape(h, w)
    valid = np.isfinite(grid).all(axis=-1)
    groups = []
    for a, b, component in ((np.s_[:, :-1], np.s_[:, 1:], 0), (np.s_[:-1], np.s_[1:], 1)):
        length = np.linalg.norm(grid[b] - grid[a], axis=-1)
        safe = valid[a] & valid[b] & (length > 0)
        if not safe.any():
            raise ValueError("need a two-dimensional sheet grid")
        spacing = np.median(length[safe])
        safe &= (length >= spacing * 0.5) & (length <= spacing * 1.6)
        groups.append((ids[a][safe], ids[b][safe], length[safe], component, spacing))
    left = np.concatenate([g[0] for g in groups])
    right = np.concatenate([g[1] for g in groups])
    graph = coo_matrix((np.ones(len(left)), (left, right)), shape=(h * w,) * 2).tocsr()
    _, labels = connected_components(graph, directed=False)
    keep = labels == np.bincount(labels).argmax()
    if keep.sum() < 4:
        raise ValueError("no connected patch")
    node = np.cumsum(keep) - 1
    endpoints, lengths, targets = [], [], []
    for a, b, length, column, _ in groups:
        use = keep[a] & keep[b]
        endpoints.append(np.column_stack((node[a[use]], node[b[use]])))
        lengths.extend(length[use])
        target = np.zeros((use.sum(), 2))
        target[:, column] = length[use]
        targets.append(target)
    links = np.concatenate(endpoints)
    targets = np.concatenate(targets)
    n, m = int(keep.sum()), len(links)
    design = coo_matrix((np.tile([-1., 1.], m), (np.repeat(np.arange(m), 2), links.ravel())), shape=(m, n)).tocsr()[:, 1:]
    solved = np.vstack((np.zeros((1, 2)), spsolve((design.T @ design).tocsc(), design.T @ targets)))
    row, col = np.indices((h, w))
    baseline = np.stack((col * groups[0][-1], row * groups[1][-1]), -1)
    output = np.full((h * w, 2), np.nan)
    output[keep] = solved
    baseline[~keep.reshape(h, w)] = np.nan
    return output.reshape(h, w, 2), baseline, np.flatnonzero(keep)[links], np.asarray(lengths)


def measure(uv, grid, links, length):
    flat = uv.reshape(-1, 2)
    lengths = np.linalg.norm(flat[links[:, 1]] - flat[links[:, 0]], axis=1)
    stretch = np.abs(lengths / length - 1)
    total, flips, error, diagonal = 0, 0, [], []
    for a, b, c in ((np.s_[:-1, :-1], np.s_[:-1, 1:], np.s_[1:, :-1]), (np.s_[1:, 1:], np.s_[1:, :-1], np.s_[:-1, 1:])):
        va, vb = uv[b] - uv[a], uv[c] - uv[a]
        signed = va[..., 0] * vb[..., 1] - va[..., 1] * vb[..., 0]
        actual = np.linalg.norm(np.cross(grid[b] - grid[a], grid[c] - grid[a]), axis=-1)
        good = np.isfinite(signed) & np.isfinite(actual) & (actual > 1e-6)
        total += int(good.sum())
        flips += int((signed[good] <= 0).sum())
        error.extend(np.abs(signed[good] / actual[good] - 1))
        edge = np.linalg.norm(grid[c][good] - grid[b][good], axis=-1)
        valid_edge = edge > 1e-6
        fitted = np.linalg.norm(uv[c][good] - uv[b][good], axis=-1)
        diagonal.extend(np.abs(fitted[valid_edge] / edge[valid_edge] - 1))
    if not error:
        raise ValueError("no comparable mesh triangles")
    return dict(edge_median=float(np.median(stretch)), edge_p90=float(np.percentile(stretch, 90)),
                diagonal_p90=float(np.percentile(diagonal, 90)), face_area_p90=float(np.percentile(error, 90)),
                flips=flips, triangles=total), stretch


def heat(shape, links, values):
    counts = np.bincount(links.ravel(), minlength=int(np.prod(shape)))
    error = np.bincount(links.ravel(), weights=np.repeat(values, 2), minlength=len(counts))
    a = np.clip(error / np.maximum(counts, 1) / 0.25, 0, 1)
    colors = np.array([41, 160, 156]) + a[:, None] * [205, -72, -86]
    colors[counts == 0] = [232, 231, 220]
    return Image.fromarray(colors.reshape(*shape, 3).astype("u1"))


def run(paths, out):
    out.mkdir(exist_ok=False)
    board = Image.new("RGB", (880, 72 + 218 * len(paths)), "#edeae1")
    d = ImageDraw.Draw(board)
    d.text((22, 11), "Aurelian | Local UV distortion on real meshes", fill="#153539", font_size=23)
    d.text((22, 45), "Uniform atlas", fill="#153539", font_size=16)
    d.text((440, 45), "Fitted atlas", fill="#153539", font_size=16)
    report = []
    for i, file in enumerate(paths):
        with np.load(file, allow_pickle=False) as data:
            grid = data["X"].astype(float)
        uv, uniform, links, length = chart(grid)
        metrics = {"input": str(file), "edges": len(links)}
        for key, coords, x in (("uniform", uniform, 22), ("fit", uv, 440)):
            metrics[key], error = measure(coords, grid, links, length)
            tile = heat(grid.shape[:2], links, error)
            tile.thumbnail((400, 173))
            y = 72 + 218 * i
            board.paste(tile, (x, y))
            d.text((x, y + 180), f"{file.stem}  |  P90 stretch {metrics[key]['edge_p90']:.1%}  |  flips {metrics[key]['flips']}", fill="#153539")
        np.savez_compressed(out / f"{i:02}-uv.npz", uv=uv, uniform=uniform)
        report.append(metrics)
    board.save(out / "flattening.png")
    (out / "flattening.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("mesh", type=Path, nargs="+")
    a = p.parse_args()
    run(a.mesh, a.output)
