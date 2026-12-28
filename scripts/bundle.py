"""Grid relaxation and volume factory for single-sheet growth."""

import numpy as np
import time
from shard import SVol


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


class Tr:
    def __init__(s, V, p, n, up, GH, GW):
        s.V = V
        s.lim = np.array(V.shape) - 4
        s.GH, s.GW = GH, GW
        s.X = np.full((GH, GW, 3), np.nan)
        s.st = np.zeros((GH, GW), "i1")
        s.votes = np.zeros((GH, GW), "i2")
        s.conf = np.full((GH, GW), np.nan, "f4")
        s.nw = np.full((GH, GW), -1, "i2")
        s.wi = 0
        n = unit(np.array(n, float))
        up = np.array(up, float)
        up = unit(up - (up @ n) * n)
        s.e = (up, np.cross(n, up))
        s.p = np.array(p, float)
        s.n = n
        s.t = time.time()

    def relax(s, it=30):
        # even out the grid spacing by sliding points inside the sheet only
        k = np.isfinite(s.X).all(-1)
        X = np.nan_to_num(s.X)
        for _ in range(it):
            F = np.zeros_like(X)
            N = np.zeros(k.shape)
            for ax in (0, 1):
                a = [slice(None)] * 2
                b = [slice(None)] * 2
                a[ax] = slice(None, -1)
                b[ax] = slice(1, None)
                a, b = tuple(a), tuple(b)
                g = k[a] & k[b]
                v = X[b] - X[a]
                l = np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6
                f = np.where(g[..., None], 0.5 * (l - 20) * v / l, 0)
                F[a] += f
                F[b] -= f
                N[a] += g
                N[b] += g
            # squareness
            a, b, c_, d = (
                (slice(None, -1), slice(None, -1)),
                (slice(1, None), slice(1, None)),
                (slice(None, -1), slice(1, None)),
                (slice(1, None), slice(None, -1)),
            )
            g = k[a] & k[b] & k[c_] & k[d]
            for u_, v_ in ((a, b), (c_, d)):
                v = X[v_] - X[u_]
                l = np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6
                f = np.where(g[..., None], 0.25 * (l - 28.28) * v / l, 0)
                F[u_] += f
                F[v_] -= f
            gy = np.zeros_like(X)
            gx = np.zeros_like(X)
            gy[1:-1] = np.where((k[2:] & k[:-2])[..., None], X[2:] - X[:-2], 0)
            gx[:, 1:-1] = np.where(
                (k[:, 2:] & k[:, :-2])[..., None], X[:, 2:] - X[:, :-2], 0
            )
            n = unit(np.cross(gy, gx))
            F -= (F * n).sum(-1, keepdims=True) * n
            F[(np.abs(n).sum(-1) < 0.5)] = 0
            X += np.clip(0.5 * F, -1.5, 1.5) * k[..., None]
        s.X = np.where(k[..., None], X, np.nan)


def volume(s, vid):
    return SVol(
        f"{s}/representations/predictions/surfaces/{vid}-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/",
        lvl=0,
        cap=2500,
        n=32,
    )
