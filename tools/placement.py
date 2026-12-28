"""Equal-request comparison. Selection functions see only a mesh, never reference distances."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from assisted import propagate


def choose(x):
    valid = np.isfinite(x).all(-1)
    h, w = valid.shape
    y, c = np.indices(valid.shape)
    grid = valid & ((y - h // 2) % 16 == 0) & ((c - w // 2) % 16 == 0)
    ids = np.full(valid.shape, -1, int)
    ids[valid] = np.arange(valid.sum())
    coords = np.argwhere(valid)
    if not grid.any():
        return dict(grid=grid, flat=grid.copy(), bent=grid.copy())
    edge = []
    for axis in (0, 1):
        a = ids.swapaxes(axis, 0)
        delta = np.diff(x.swapaxes(axis, 0).astype(float), axis=0)
        length = np.linalg.norm(delta, axis=-1)
        tangent = delta / np.maximum(length[..., None], 1e-9)
        turn = np.nan_to_num(np.linalg.norm(np.diff(tangent, axis=0), axis=-1))
        bend = np.maximum(
            np.pad(turn, ((0, 1), (0, 0))), np.pad(turn, ((1, 0), (0, 0)))
        )
        cost = 1 + np.minimum((bend / 0.16) ** 2, 4)
        ok = (length > 10) & (length < 32)
        edge.append((a[:-1][ok], a[1:][ok], cost[ok]))
    src, dst, cost = map(np.concatenate, zip(*edge))
    graph = coo_matrix((cost, (src, dst)), shape=(len(coords),) * 2).tocsr()

    def sample(bent):
        used = np.zeros(len(coords), bool)
        dist = np.full(len(coords), np.inf)
        idx = np.argmin(((coords - [h // 2, w // 2]) ** 2).sum(1))
        for _ in range(int(grid.sum())):
            used[idx] = True
            d = (
                dijkstra(graph, directed=False, indices=idx)
                if bent
                else np.linalg.norm(coords - coords[idx], axis=1)
            )
            dist = np.minimum(dist, d)
            idx = np.argmax(np.where(used, -1, dist))
        out = np.zeros_like(grid)
        out[valid] = used
        return out

    return dict(grid=grid, flat=sample(False), bent=sample(True))


def compare(x, s):
    requests = choose(x)
    union = np.logical_or.reduce(list(requests.values()))
    test = np.isfinite(x).all(-1) & np.isfinite(s)
    if union.any():
        test &= distance_transform_edt(~union) > 4
    near = test & (s < 3)
    far = test & (s > 8)
    for method, locations in requests.items():
        votes = np.zeros_like(s, dtype="i1")
        votes[locations & (s < 3)] = -1
        votes[locations & np.isfinite(s) & (s > 8)] = 1
        score = propagate(x, votes)
        for cut in (0.1, 0.25):
            reject = score > cut
            yield [
                method,
                cut,
                locations.sum(),
                (votes != 0).sum(),
                (votes > 0).sum(),
                test.sum(),
                near.sum(),
                far.sum(),
                (near & reject).sum(),
                (far & reject).sum(),
            ]
