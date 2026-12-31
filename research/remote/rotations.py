"""24 right-handed cube rotations, paired with the sparse voxel indices."""

from itertools import permutations, product
import torch


def parity(order):
    return (-1) ** sum(a > b for j, a in enumerate(order) for b in order[j + 1 :])


ROTATIONS = [
    (order, signs)
    for order in permutations(range(3))
    for signs in product((1, -1), repeat=3)
    if parity(order) * signs[0] * signs[1] * signs[2] == 1
]


def rotate(x, p, n, choice):
    order, signs = ROTATIONS[choice]
    d = x.shape[-1]
    if tuple(x.shape) != (1, 1, d, d, d):
        raise ValueError("one cubic crop required")
    y = x.permute(0, 1, *(i + 2 for i in order)).flip(
        [i + 2 for i, s in enumerate(signs) if s < 0]
    )

    def remap(idx):
        q = idx.clamp_min(0)
        axes = (q // (d * d), q // d % d, q % d)
        z, r, c = [axes[i] if s == 1 else d - 1 - axes[i] for i, s in zip(order, signs)]
        return torch.where(idx < 0, idx, (z * d + r) * d + c)

    return y.contiguous(), remap(p), remap(n)
