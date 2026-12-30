"""Experimental raw 3D ink detector. Run directly for a synthetic CPU test.

Inference takes only one raw 96³ cube per example, 0.864 mm at 9 µm.
All normalization is per crop. Use fixed weights and settings across scrolls.
Simple weighted averaging of overlapping predictions can be done externally.
Meshes may inform training bags only. Keep the physical highest z third of each
evaluation scan out of all training, including any corresponding reconstruction.
See https://scrollprize.org/prizes#3d-ink-detection-prize for the full rules.

This prototype has no weights or evidence of legibility on real scans.
"""

import torch
from torch import nn
from torch.nn import functional as F

SIDE = 96


def conv(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(4, cout),
        nn.SiLU(),
    )


class InkNet(nn.Module):
    """Small 3D encoder-decoder with full-resolution spatial detail skip."""

    def __init__(self):
        super().__init__()
        self.detail = conv(1, 4)
        self.half_res = nn.Sequential(conv(4, 12, 2), conv(12, 12))
        self.quarter = nn.Sequential(conv(12, 24, 2), conv(24, 24))
        self.context = nn.Sequential(conv(24, 40, 2), conv(40, 40), conv(40, 24))
        self.up_quarter = conv(48, 12)
        self.up_half = conv(24, 4)
        self.out = nn.Sequential(conv(8, 4), nn.Conv3d(4, 1, 1))

    @staticmethod
    def _join(coarse, fine):
        up = F.interpolate(
            coarse, size=fine.shape[2:], mode="trilinear", align_corners=False
        )
        return torch.cat((up, fine), dim=1)

    def forward(self, raw):
        if raw.ndim != 5 or raw.shape[1:] != (1, SIDE, SIDE, SIDE):
            raise ValueError("expected B x 1 x 96 x 96 x 96 CT values")
        x = raw.float()
        var, mean = torch.var_mean(x, dim=(2, 3, 4), correction=0, keepdim=True)
        x = ((x - mean) * torch.rsqrt(var + 1e-6)).clamp(-6, 6)
        full = self.detail(x)
        half = self.half_res(full)
        quarter = self.quarter(half)
        q = self.up_quarter(self._join(self.context(quarter), quarter))
        h = self.up_half(self._join(q, half))
        return self.out(self._join(h, full)).squeeze(1)


def slab_loss(
    logits, positive_bags, verified_negative, *, temperature=0.25, neg_weight=1.0
):
    """Weak supervision using only explicit positive slabs and confirmed blanks.

    logits: B,Z,Y,X. All indices address logits.flatten(), batch included.
    positive_bags: N,K long tensor. One row per confirmed ink site, listing
    possible voxels along the recto normal, padded with -1. Keep bags thin and
    on a single sheet. Empty rows are ignored. Normalized log-sum-exp smoothly
    approximates the largest logit without favoring longer bags.
    verified_negative: 1-D long tensor of individually confirmed blank voxels.
    Include adjacent winding sites ONLY when independently verified blank.
    Unlabeled voxels outside the bags have zero direct gradient.
    """
    if logits.ndim != 4 or positive_bags.ndim != 2 or verified_negative.ndim != 1:
        raise ValueError("expected BZYX logits, NK bags and M verified negatives")
    if temperature <= 0 or neg_weight < 0:
        raise ValueError("invalid temperature or negative weight")
    if any(ids.dtype != torch.long for ids in (positive_bags, verified_negative)):
        raise TypeError("indices must be torch.long")
    flat = logits.reshape(-1)
    if (positive_bags < -1).any() or (verified_negative < 0).any():
        raise ValueError("only -1 padding in positive bags is permitted")
    # index_select rejects out-of-bounds indices, including indices from other batches.
    bags = positive_bags[(positive_bags >= 0).any(dim=1)]
    valid = bags >= 0
    if bags.numel():
        if torch.isin(bags[valid], verified_negative).any():
            raise ValueError("a positive bag contains a verified negative")
        crop = bags.clamp_min(0) // logits[0].numel()
        if (
            crop.masked_fill(~valid, -1).amax(1)
            != crop.masked_fill(~valid, len(logits)).amin(1)
        ).any():
            raise ValueError("a positive bag cannot span crops")
        values = (
            flat.index_select(0, bags.clamp_min(0).flatten()).float().reshape_as(bags)
        )
        scores = (values / temperature).masked_fill(~valid, -torch.inf)
        pooled = temperature * (scores.logsumexp(dim=1) - valid.sum(1).float().log())
        pos = F.softplus(-pooled).mean()
    else:
        pos = flat[:0].float().sum()
    negatives = flat.index_select(0, verified_negative).float()
    neg = F.softplus(negatives).sum() / max(1, negatives.numel())
    return pos + neg_weight * neg


def smoke():
    """Validate crop isolation and sparse supervision, using only invented values."""
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with torch.device("cpu"):
        net = InkNet().eval()
        cubes = torch.randint(0, 256, (2, 1, SIDE, SIDE, SIDE), dtype=torch.uint8)
        with torch.inference_mode():
            one = net(cubes[:1])
            together = net(cubes)
            assert one.shape == (1, SIDE, SIDE, SIDE) and torch.isfinite(together).all()
            torch.testing.assert_close(one[0], together[0], atol=2e-5, rtol=1e-4)
        bags = torch.tensor([[0, 1, -1], [-1, -1, -1]])
        blank = torch.tensor([4])
        test = torch.zeros(1, 1, 1, 6, requires_grad=True)
        slab_loss(test, bags, blank).backward()
        grad = test.grad.flatten()
        assert (grad[:2] < 0).all() and grad[4] > 0
        assert not grad[[2, 3, 5]].count_nonzero()
        nothing = slab_loss(test, bags[1:], blank[:0])
        assert (
            nothing.item() == 0
            and not torch.autograd.grad(nothing, test)[0].count_nonzero()
        )
        net.train()
        value = slab_loss(net(cubes[:1]), bags, blank)
        value.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        assert norm.item() > 0
        print(
            f"CPU smoke passed | {sum(p.numel() for p in net.parameters()):,} parameters"
            f" | synthetic loss {value.item():.4f} | gradient norm {norm.item():.4f}"
        )


if __name__ == "__main__":
    smoke()
