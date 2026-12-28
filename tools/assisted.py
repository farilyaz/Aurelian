"""Conservative mesh correction using sparse reviewer decisions on a grid."""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def propagate(x, marks, spacing=20):
    """marks: 1 for wrong sheet, -1 for correct, 0 for unknown."""
    valid = np.isfinite(x).all(-1)
    if marks.shape != valid.shape or not np.isin(marks, [-1, 0, 1]).all():
        raise ValueError("Expected a matching -1, 0, 1 mask")
    if (marks[~valid] != 0).any():
        raise ValueError("A reviewer mark falls outside the mesh")
    # A screened graph Laplacian interpolates local decisions. The weak
    # prior reverts to zero where no review is available.
    ids = np.arange(valid.size).reshape(valid.shape)
    edges = []
    for axis in (0, 1):
        grid = x.swapaxes(axis, 0).astype(float)
        idx = ids.swapaxes(axis, 0)
        step = np.diff(grid, axis=0)
        length = np.linalg.norm(step, axis=-1)
        unit = step / np.maximum(length[..., None], 1e-7)
        turn = np.nan_to_num(np.linalg.norm(np.diff(unit, axis=0), axis=-1))
        bend = np.maximum(
            np.pad(turn, ((0, 1), (0, 0))), np.pad(turn, ((1, 0), (0, 0)))
        )
        ok = (length > 0.5 * spacing) & (length < 1.6 * spacing)
        weight = 1 / (1 + (bend / 0.16) ** 2)
        edges.append((idx[:-1][ok], idx[1:][ok], weight[ok]))
    a, b, v = map(np.concatenate, zip(*edges))
    graph = coo_matrix((v, (a, b)), shape=(valid.size,) * 2).tocsr()
    graph = graph + graph.T
    m = marks.ravel().astype(float)
    mat = diags(graph.sum(axis=1).A1 + 0.004 + 100 * np.abs(m)) - graph
    return spsolve(mat, 100 * m).reshape(valid.shape)
