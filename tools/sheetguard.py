"""Seed-connected pruning of sharp changes in a regular papyrus mesh."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def risk(x, seed=None, spacing=20.0, power=4):
    """Least accumulated bending cost from seed. Coordinates in isotropic voxels."""
    x = np.asarray(x, float)
    h, w, _ = x.shape
    seed = (h // 2, w // 2) if seed is None else seed
    valid = np.isfinite(x).all(-1)
    if not valid[seed]:
        return np.full((h, w), np.inf)
    indices = np.arange(h * w).reshape(h, w)
    edges = []
    for axis in (0, 1):
        grid = x.swapaxes(axis, 0)
        ids = indices.swapaxes(axis, 0)
        delta = np.diff(grid, axis=0)
        length = np.linalg.norm(delta, axis=-1)
        tangent = delta / np.maximum(length[..., None], 1e-6)
        bend = np.linalg.norm(np.diff(tangent, axis=0), axis=-1) * spacing
        bend = np.nan_to_num(bend)
        turn = np.maximum(
            np.pad(bend, ((1, 0), (0, 0))), np.pad(bend, ((0, 1), (0, 0)))
        )
        cost = 1 + (turn / 2) ** power
        ok = (length > 0.5 * spacing) & (length < 1.6 * spacing)
        edges.append((ids[:-1][ok], ids[1:][ok], cost[ok]))
    a, b, c = map(np.concatenate, zip(*edges))
    graph = coo_matrix((c, (a, b)), shape=(h * w, h * w)).tocsr()
    return dijkstra(graph, directed=False, indices=indices[seed]).reshape(h, w)


def keep(x, seed=None, budget=102.0, spacing=20.0):
    return risk(x, seed, spacing, power=2) <= budget


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    import tifffile as tif

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="front NPZ or tifxyz directory")
    cli.add_argument("output", type=Path, help="new directory for TIFF coordinates")
    cli.add_argument("--seed", type=int, nargs=2, metavar=("ROW", "COL"))
    cli.add_argument("--spacing", type=float, default=20)
    cli.add_argument("--budget", type=float, default=102)
    cli.add_argument(
        "--marks",
        type=Path,
        help="CSV with row,col,vote header. Use -1 for keep or 1 for wrong sheet",
    )
    cli.add_argument(
        "--threshold",
        type=float,
        default=0.10,
        help="assisted rejection threshold, e.g. 0.25",
    )
    cli.add_argument(
        "--preview", action="store_true", help="write recommendations only, no mesh"
    )
    args = cli.parse_args()
    if args.preview and not args.marks:
        cli.error("--preview needs --marks")
    if not 0 < args.threshold < 1:
        cli.error("threshold must be between zero and one")
    if args.spacing <= 0 or args.budget < 0:
        cli.error("spacing must be positive and budget nonnegative")
    if args.source.is_dir():
        x = np.stack(
            [tif.imread(args.source / f"{axis}.tif") for axis in "zyx"], -1
        ).astype(float)
        x[(x < 0).any(-1)] = np.nan
    else:
        x = np.load(args.source)["X"]
    seed = tuple(args.seed) if args.seed else (x.shape[0] // 2, x.shape[1] // 2)
    if not args.marks and (
        any(i < 0 or i >= n for i, n in zip(seed, x.shape))
        or not np.isfinite(x[seed]).all()
    ):
        cli.error("select a valid seed with --seed ROW COL")
    if args.marks:
        import csv
        from assisted import propagate

        marks = np.zeros(x.shape[:2], dtype="i1")
        with args.marks.open() as src:
            for entry in csv.DictReader(src):
                row, col, vote = [int(entry[k]) for k in ("row", "col", "vote")]
                if not (
                    0 <= row < x.shape[0] and 0 <= col < x.shape[1] and vote in (-1, 1)
                ):
                    cli.error("invalid checkpoint")
                if marks[row, col]:
                    cli.error("duplicate checkpoint")
                marks[row, col] = vote
        scores = propagate(x, marks, args.spacing)
        mask = np.isfinite(x).all(-1) & (scores <= args.threshold)
    else:
        mask = keep(x, seed, args.budget, args.spacing)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.marks:
        from review import export_review

        review_dir = args.output if args.preview else args.output / "review"
        review_dir.mkdir(exist_ok=True)
        stats = export_review(review_dir, x, marks, scores, args.threshold)
        print(
            "Suggested exclusion: {flagged} cells ({fraction:.1%}), {regions} regions".format(
                **stats
            )
        )
        if stats["flagged_without_keep"]:
            print(
                f"Warning: {stats['flagged_without_keep']} flagged cells lie on grid components without a same-sheet vote. Check the starting point and winding before accepting this cut."
            )
        if stats["fraction"] > 0.25:
            print(
                "Large proposed cut. Inspect regions.csv against raw slices before using this result."
            )
        if args.preview:
            raise SystemExit(0)
    for i, axis in enumerate("zyx"):
        tif.imwrite(
            args.output / f"{axis}.tif", np.where(mask, x[..., i], -1).astype("f4")
        )
    meta = dict(
        type="seg", format="tifxyz", scale=[1 / args.spacing] * 2, uuid=args.output.name
    )
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Kept {mask.sum()} of {np.isfinite(x).all(-1).sum()} cells")
