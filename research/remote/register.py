"""Compare candidate native mesh registrations against rendered CT, without ink labels."""

import json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
DOC = json.loads((HERE / "sources.json").read_text())
NATIVE = {r["name"]: r for r in DOC["entries"] if r["plane"] == 14}
SPLITS = {
    "w035": "train",
    "w039": "train",
    "w040": "train",
    "w041": "val",
    "w044": "test",
}


def basis(t):
    # Cubic Hermite with centered interior differences. Reject incomplete neighborhoods.
    t = t[:, None]
    return (
        np.column_stack(
            [
                -t + 2 * t * t - t**3,
                2 - 5 * t * t + 3 * t**3,
                t + 4 * t * t - 3 * t**3,
                -t * t + t**3,
            ]
        )
        / 2,
        np.column_stack(
            [
                -1 + 4 * t - 3 * t * t,
                -10 * t + 9 * t * t,
                1 + 8 * t - 9 * t * t,
                -2 * t + 3 * t * t,
            ]
        )
        / 2,
    )


def locate(mesh, rc, canvas):
    rc = np.asarray(rc, float)
    uv = (rc + 0.5) * np.array(mesh.shape[:2]) / canvas
    base = np.floor(uv).astype(int)
    valid = ((base >= 1) & (base + 2 < mesh.shape[:2])).all(1)
    r, c = np.clip(base, 1, np.array(mesh.shape[:2]) - 3).T
    b = mesh[
        r[:, None, None] + np.arange(-1, 3)[None, :, None],
        c[:, None, None] + np.arange(-1, 3),
    ]
    valid &= (np.isfinite(b) & (b > 0)).all((1, 2, 3))
    y, dy = basis(uv[:, 0] - r)
    x, dx = basis(uv[:, 1] - c)

    def f(a, d):
        return np.einsum("ij,ik,ijkm->im", a, d, b)

    p = f(y, x)
    n = np.cross(f(y, dx), f(dy, x))
    length = np.linalg.norm(n, axis=1)
    valid &= (length > 1e-5) & np.isfinite(length)
    return p, n / np.maximum(length[:, None], 1e-9), valid


def checked_read(arr, lo, hi):
    # Sparse Zarr stores can silently substitute fill values. Require the touched chunks.
    from itertools import product

    lo = np.asarray(lo, int)
    hi = np.asarray(hi, int)
    if (lo < 0).any() or (hi > arr.shape).any() or (hi <= lo).any():
        raise ValueError("invalid array bounds")
    if hasattr(arr, "chunk_store"):
        for ijk in product(
            *(range(a // s, (b - 1) // s + 1) for a, b, s in zip(lo, hi, arr.chunks))
        ):
            if arr._chunk_key(ijk) not in arr.chunk_store:
                raise ValueError("missing chunk " + str(ijk))
    return np.asarray(arr[tuple(map(slice, lo, hi))])


def sample(raw, pts):
    q = pts[:, ::-1]
    lo = np.floor(q.min(0)).astype(int)
    hi = np.floor(q.max(0)).astype(int) + 2
    block = checked_read(raw, lo, hi)
    return map_coordinates(block.astype("f4"), (q - lo).T, order=1, prefilter=False)


def metrics(a, b):
    def corr(x, y):
        x = x - x.mean(1, keepdims=True)
        y = y - y.mean(1, keepdims=True)
        return (x * y).sum(1) / np.maximum(
            1e-9, np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        )

    rho = corr(a, b)
    lag = np.stack([corr(a[:, 3:-3], b[:, 3 + i : 25 + i]) for i in range(-3, 4)])
    return dict(
        n=len(a),
        median_r=float(np.median(rho)),
        p10_r=float(np.percentile(rho, 10)),
        median_lag=float(np.median(abs(lag.argmax(0) - 3))),
    )


def calibrate(raw, surface, meshes, count=200, *, workers=1):
    if surface.shape[0] != 28 or count < 200:
        raise ValueError("need 28 slices and 200 verification points")
    if len(meshes) != 2:
        raise ValueError("compare both meshes")
    rng = np.random.default_rng(731)
    shape = surface.shape[1:]
    # Distinct spatial bins. No ink, supervision, or training scores enter selection.
    cells = rng.permutation(40 * 40)
    points = (
        (np.array(np.unravel_index(cells, (40, 40))).T + rng.random((len(cells), 2)))
        * shape
        / 40
    )
    rc = points.astype(int)
    candidates = {name: locate(mesh, rc, shape) for name, mesh in meshes.items()}
    keys = [
        (name, sign, center)
        for name in meshes
        for sign in (1, -1)
        for center in (13.5, 14)
    ]
    refs = []
    pred = {k: [] for k in keys}
    sites = []

    def profile(i):
        r, c = rc[i]
        if not all(v[2][i] for v in candidates.values()):
            return None
        ref = checked_read(surface, [0, r, c], [28, r + 1, c + 1])[:, 0, 0].astype(
            float
        )
        if ref.std() < 3:
            return None
        values = {}
        for name, (p, n, _) in candidates.items():
            options = [k for k in keys if k[0] == name]
            offsets = np.concatenate(
                [sign * (np.arange(28) - center) for _, sign, center in options]
            )
            vals = sample(raw, p[i] + n[i] * offsets[:, None])
            values.update(zip(options, vals.reshape(-1, 28)))
        return [int(r), int(c)], ref, values

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(rc), workers):
            for value in executor.map(
                profile, range(start, min(start + workers, len(rc)))
            ):
                if value is None:
                    continue
                site, ref, values = value
                for key, data in values.items():
                    pred[key].append(data)
                refs.append(ref)
                sites.append(site)
                if len(refs) == 2 * count:
                    break
            if len(refs) == 2 * count:
                break
    if len(refs) != 2 * count:
        raise ValueError("insufficient common support")
    a = np.array(refs)
    ranks = sorted(
        [(metrics(a[:count], np.array(pred[k][:count]))["median_r"], k) for k in keys],
        reverse=True,
    )
    score, (name, sign, center) = ranks[0]
    evidence = metrics(a[count:], np.array(pred[ranks[0][1]][count:]))
    gap = score - ranks[1][0]
    passed = (
        gap >= 0.01
        and score >= 0.95
        and evidence["median_r"] >= 0.95
        and evidence["median_lag"] <= 1
        and evidence["p10_r"] >= 0.80
    )
    return dict(
        mesh=name,
        sign=sign,
        center=center,
        passed=bool(passed),
        selection_r=score,
        gap=gap,
        verification=evidence,
        sites=sites,
        ranked=ranks,
    )
