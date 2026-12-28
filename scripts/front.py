"""Local front growth on M7 predictions. Run tools/trace_seed.py for the CLI."""

import os, time, numpy as np
from ridge import connected

USE_RIDGE = os.environ.get("TRACE_RIDGE") == "1"
from bundle import volume, Tr, unit

__all__ = ["volume", "Tr", "unit", "grow", "start", "snap", "samp", "USE_RIDGE"]
from scipy.ndimage import label

OF = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
THK = 9.0


def samp(V, P):
    sh = P.shape[:-1]
    Q = np.clip(P.reshape(-1, 3), 1, np.array(V.shape) - 3)
    f = np.floor(Q).astype("i8")
    w = (Q - f).astype("f4")
    out = np.zeros(len(Q), "f4")
    c = V.c
    key = lambda a: a[:, 0] * 10**8 + a[:, 1] * 10**4 + a[:, 2]
    cr = [f + np.array(o) for o in np.ndindex(2, 2, 2)]
    ks = [key(g // c) for g in cr]
    u = np.unique(np.concatenate([np.unique(k) for k in ks]))
    cs = [(int(a // 10**8), int(a // 10**4 % 10**4), int(a % 10**4)) for a in u]
    V.ensure(cs)
    pool = np.stack(
        [np.zeros((c,) * 3, "u1") if V.C[t] is None else V.C[t] for t in cs]
    )
    for o, g, k in zip(np.ndindex(2, 2, 2), cr, ks):
        m = g % c
        ww = np.prod([w[:, i] if o[i] else 1 - w[:, i] for i in range(3)], 0)
        out += ww * pool[np.searchsorted(u, k), m[:, 0], m[:, 1], m[:, 2]]
    return out.reshape(sh)


def snap(V, P, N, R=8, far=3.5):
    d = np.arange(-R, R + 0.01, 0.5)
    on = samp(V, P[:, None] + d[None, :, None] * N[:, None]) > 60
    n = len(P)
    len(d) // 2
    idx = np.where(on, np.abs(d)[None], 99.0)
    j = idx.argmin(1)
    ok = idx[np.arange(n), j] <= far
    lo, hi = j.copy(), j.copy()
    for _ in range(len(d)):
        a = (lo > 0) & on[np.arange(n), np.maximum(lo - 1, 0)]
        b = (hi < len(d) - 1) & on[np.arange(n), np.minimum(hi + 1, len(d) - 1)]
        if not (a | b).any():
            break
        lo -= a
        hi += b
    th = (hi - lo + 1) * 0.5
    return P + ((d[lo] + d[hi]) / 2)[:, None] * N, ok & (th <= THK), th


F7 = np.arange(1, 8) / 8
O5 = np.arange(-2, 3)


def path(
    V, A, B, N
):  # share of the straight step A->B lying within 2 voxels of predicted papyrus
    if USE_RIDGE:
        offsets = np.arange(-4, 5)
        points = (
            A[:, None, None]
            + (B - A)[:, None, None] * F7[None, :, None, None]
            + N[:, None, None] * offsets[None, None, :, None]
        )
        return connected(samp(V, points)).astype(float)
    P = (
        A[:, None, None]
        + (B - A)[:, None, None] * F7[None, :, None, None]
        + N[:, None, None] * O5[None, None, :, None]
    )
    return (samp(V, P).max(2) > 60).mean(1)


def fit(X, k, Y0, X0, R=4):
    # weighted plane+curvature fit of known cells around each target
    H, W = k.shape
    dy, dx = np.mgrid[-R : R + 1, -R : R + 1]
    dy, dx = dy.ravel(), dx.ravel()
    yy, xx = Y0[:, None] + dy, X0[:, None] + dx
    i = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    yc, xc = np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)
    g = i & k[yc, xc]
    w = g * np.exp(-(dy**2 + dx**2) / 8.0)
    Q = np.where(g[..., None], np.nan_to_num(X[yc, xc]), 0)
    A = np.stack([np.ones(len(dy)), dy, dx, dy**2 / 2, dy * dx, dx**2 / 2], -1).astype(
        float
    )
    M = np.einsum("nk,ki,kj->nij", w, A, A) + np.diag([1e-6, 1e-3, 1e-3, 6, 6, 6]) * 0.5
    b = np.einsum(
        "nk,ki,nkc->nic",
        w,
        A,
        Q
        - Q.sum(1, keepdims=True) / np.maximum(g.sum(1), 1)[:, None, None] * 0
        - X_mean(Q, g)[:, None],
    )
    s = np.linalg.solve(M, b)
    return (
        s[:, 0] + X_mean(Q, g),
        unit(np.cross(s[:, 1], s[:, 2])),
        np.linalg.norm(s[:, 1], axis=1),
        np.linalg.norm(s[:, 2], axis=1),
    )


def X_mean(Q, g):
    return Q.sum(1) / np.maximum(g.sum(1), 1)[:, None]


def start(T):
    p, n = T.p[None], T.n[None]
    c, ok, _ = snap(T.V, p, n, far=6)
    if not ok[0]:
        return False
    cy, cx = T.GH // 2, T.GW // 2
    for a in range(-1, 2):
        for b in range(-1, 2):
            q = c + a * 20 * T.e[0] + b * 20 * T.e[1]
            r, o, _ = snap(T.V, q, n, far=5)
            if o[0]:
                T.X[cy + a, cx + b] = r[0]
                T.st[cy + a, cx + b] = 1
    return (T.st > 0).sum() >= 7


def grow(T, rounds=400, log=20):
    V = T.V
    bad = np.zeros(T.st.shape, "i2")
    lim = np.array(V.shape) - 70
    for t in range(rounds):
        k = T.st > 0
        nb = sum(
            np.roll(np.roll(np.pad(k, 1), a, 0), b, 1)[1:-1, 1:-1].astype(int)
            for a, b in OF
        )
        c = (~k) & (nb >= 3) & (bad < 3)
        c[[0, -1]] = 0
        c[:, [0, -1]] = 0
        y, x = np.nonzero(c)
        if not len(y):
            break
        P, N, _, _ = fit(T.X, k, y, x)
        P, ok, th = snap(V, P, N)
        ok &= ((P > 70) & (P < lim)).all(1)
        good = np.zeros(len(y))
        tot = np.zeros(len(y))
        for a, b in OF:
            g = k[y + a, x + b] & ok
            if not g.any():
                continue
            A = T.X[y[g] + a, x[g] + b]
            L = np.linalg.norm(P[g] - A, axis=1) / (20 * np.hypot(a, b))
            s = (path(V, A, P[g], N[g]) >= 0.85) & (L > 0.6) & (L < 1.5)
            tot[g] += 1
            good[g] += s
        ok &= (good >= 3) & (good >= 0.75 * tot)
        bad[y[~ok], x[~ok]] += 1
        T.X[y[ok], x[ok]] = P[ok]
        T.st[y[ok], x[ok]] = 1
        T.nw[y[ok], x[ok]] = t
        T.relax(4)
        if (
            t % 5 == 4
        ):  # keep the grid centred on the sheet after sliding; drop cells that lost it, let blocked places be tried again
            k = T.st > 0
            y, x = np.nonzero(k)
            P, N, _, _ = fit(T.X, k, y, x, R=2)
            q, o, _ = snap(V, T.X[y, x], N)
            T.X[y[o], x[o]] = q[o]
            T.X[y[~o], x[~o]] = np.nan
            T.st[y[~o], x[~o]] = 0
        if t % 20 == 19:
            bad[:] = np.minimum(bad, 2) * (bad < 3) + 2 * (bad >= 3)
        L, n = label(T.st > 0)
        l = L[T.GH // 2, T.GW // 2] or (np.bincount(L[L > 0]).argmax() if n else 0)
        dr = (T.st > 0) & (L != l)
        T.X[dr] = np.nan
        T.st[dr] = 0
        if log and t % log == 0:
            print(
                t,
                "cells",
                int((T.st > 0).sum()),
                "added",
                int(ok.sum()),
                "of",
                len(ok),
                round(time.time() - T.t),
                "s MB",
                V.bytes // 10**6,
                flush=True,
            )
        if t > 40 and ok.sum() < 2 and (bad[c] >= 2).all():
            break
