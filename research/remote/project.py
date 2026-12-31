"""Convert registered training-only XYZ sites into compact sparse supervision."""

import numpy as np
from ink import SIDE


def project(origin_zyx, xyz, normals, labels, supervised, clearance):
    """clearance is a reviewed boolean. True means +/-1 sample stays on this recto."""
    xyz = np.asarray(xyz, float)
    normals = np.asarray(normals, float)
    labels = np.asarray(labels)
    if xyz.shape != (len(labels), 3) or xyz.shape != normals.shape:
        raise ValueError("XYZ shape")
    mask = np.asarray(supervised, bool) & np.asarray(clearance, bool)
    if mask.shape != labels.shape or labels.ndim != 1:
        raise ValueError("mask")
    norms = np.linalg.norm(normals, axis=1)
    mask &= (
        np.isfinite(xyz).all(1)
        & np.isfinite(norms)
        & (norms > 1e-6)
        & np.isin(labels, [0, 1])
    )
    pos, neg = [], set()
    for p, n, y in zip(xyz[mask], normals[mask] / norms[mask, None], labels[mask]):
        q = np.rint((p + np.arange(-1, 2)[:, None] * n)[:, ::-1] - origin_zyx).astype(
            int
        )
        if np.any(q < 0) or np.any(q >= SIDE):
            continue
        indices = np.ravel_multi_index(q.T, (SIDE,) * 3)
        if y == 1:
            pos.append((int(indices[1]), *sorted(set(indices) - {indices[1]})))
        else:
            neg.add(int(indices[1]))
    # Drop ambiguous locations rather than forcing conflicting evidence.
    conflict = neg.intersection(i for bag in pos for i in bag)
    pos = sorted({bag for bag in pos if conflict.isdisjoint(bag)})
    bags = np.full((len(pos), 3), -1, dtype=np.int64)
    for i, bag in enumerate(pos):
        bags[i, : len(bag)] = bag
    return bags, np.array(sorted(neg - conflict), dtype=np.int64)


if __name__ == "__main__":
    a, b = project(
        [100, 20, 30],
        [[31, 22, 104], [35, 25, 105], [32, 23, 104], [36, 26, 104]],
        [[0, 0, 1]] * 4,
        [1, 0, 1, 1],
        [1, 1, 0, 1],
        [1, 1, 1, 0],
    )
    assert a.tolist() == [[z * 96**2 + 2 * 96 + 1 for z in (4, 3, 5)]]
    assert b.tolist() == [5 * 96**2 + 5 * 96 + 5]
    a, b = project([0, 0, 0], [[3, 3, 3]] * 2, [[1, 0, 0]] * 2, [0, 1], [1, 1], [1, 1])
    assert a.size == b.size == 0
    print("projection, masking and conflicting label checks passed")
