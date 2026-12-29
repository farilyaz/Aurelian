"""Turn sparse sheet decisions into an editable mask with graph distances."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def score(x, votes, spacing=20, decay=16):
    valid = np.isfinite(x).all(-1)
    if votes.shape != valid.shape or not np.isin(votes, [-1, 0, 1]).all():
        raise ValueError("expected a matching ternary vote array")
    if (votes[~valid] != 0).any() or min(spacing, decay) <= 0:
        raise ValueError("invalid mark location or scale")

    ids = np.arange(valid.size).reshape(valid.shape)
    edges = []
    for axis in (0, 1):
        indices = ids.swapaxes(axis, 0)
        step = np.diff(x.swapaxes(axis, 0).astype(float), axis=0)
        length = np.linalg.norm(step, axis=-1)
        tangent = step / np.maximum(length[..., None], 1e-7)
        turn = np.nan_to_num(np.linalg.norm(np.diff(tangent, axis=0), axis=-1))
        bend = np.maximum(
            np.pad(turn, ((0, 1), (0, 0))), np.pad(turn, ((1, 0), (0, 0)))
        )
        ok = (length > 0.5 * spacing) & (length < 1.6 * spacing)
        cost = length / spacing + np.minimum((bend / 0.16) ** 2, 8)
        edges.append((indices[:-1][ok], indices[1:][ok], cost[ok]))
    start, end, cost = map(np.concatenate, zip(*edges))
    graph = coo_matrix((cost, (start, end)), shape=(valid.size,) * 2).tocsr()

    def support(sign):
        sources = np.flatnonzero(votes == sign)
        if not len(sources):
            return np.zeros(valid.shape)
        dist = dijkstra(graph, directed=False, indices=sources, min_only=True)
        return np.exp(-dist.reshape(valid.shape) / decay)

    field = support(1) - support(-1)
    return np.where(votes != 0, votes, field)


def combined_scores(x, votes, spacing=20):
    """Use the editor's cutoff of 0.25 for both sources of evidence."""
    from assisted import propagate

    original = propagate(x, votes, spacing)
    extended = score(x, votes, spacing, decay=30) - 0.08
    return np.maximum(original, extended)


def main():
    import argparse
    import csv
    import json
    from pathlib import Path

    from review import export_review
    import tifffile

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mesh", type=Path, help="NPZ input in the editor's ZYX convention")
    cli.add_argument(
        "marks", type=Path, help="review CSV with row, col and vote columns"
    )
    cli.add_argument("output", type=Path)
    cli.add_argument("--spacing", type=float, default=20)
    cli.add_argument("--export", action="store_true", help="also write revised tifxyz")
    args = cli.parse_args()
    with np.load(args.mesh, allow_pickle=False) as data:
        x = data["X"]
    votes = np.zeros(x.shape[:2], dtype=np.int8)
    with args.marks.open() as stream:
        for row in csv.DictReader(stream):
            r, c, vote = (int(row[key]) for key in ("row", "col", "vote"))
            if (
                not (0 <= r < votes.shape[0] and 0 <= c < votes.shape[1])
                or vote not in (-1, 1)
                or votes[r, c]
            ):
                cli.error("invalid or duplicate mark")
            votes[r, c] = vote
    scores = combined_scores(x, votes, spacing=args.spacing)
    valid = np.isfinite(x).all(-1)
    keep = valid & (scores <= 0.25)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = export_review(args.output, x, votes, scores, 0.25)
    if args.export:
        destination = args.output / "revised.tifxyz"
        destination.mkdir()
        for axis, coord in zip("zyx", np.moveaxis(x, -1, 0)):
            tifffile.imwrite(
                destination / (axis + ".tif"), np.where(keep, coord, -1).astype("f4")
            )
        meta = {
            "type": "seg",
            "format": "tifxyz",
            "scale": [1 / args.spacing] * 2,
            "uuid": args.output.name,
        }
        (destination / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
