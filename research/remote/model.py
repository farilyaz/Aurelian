"""Compact surface-grid detector. Run this file for a CPU-only synthetic check.

Inputs are B x 21 x H x W. Channels 0..16 are standardized intensities sampled
along each vertex normal in order -8..8. Channels 17..19 are local geometric cues
with fixed scaling. Channel 20 is 1 for valid vertices and 0 for missing ones.
No absolute coordinates or benchmark identities enter the model.

Outputs are B x H x W switch logits and signed displacement in profile steps
along the normal. Offsets are an auxiliary training signal, never permission to
move a mesh. Reversing the profile order reverses the offset target. When
training on real switch annotations without known offsets, omit target_offsets.
Set labels to -1 and target_offsets to NaN at missing vertices. Suppress
invalid vertices before thresholding or applying spatial peak suppression.
"""

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    """A dilated local filter with a pointwise bottleneck and a residual path."""

    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.spatial = nn.Conv2d(
            width, width, 3, padding=dilation, dilation=dilation, groups=width
        )
        self.mix = nn.Sequential(
            nn.Conv2d(width, 2 * width, 1), nn.SiLU(), nn.Conv2d(2 * width, width, 1)
        )

    def forward(self, h, valid):
        # Per-vertex normalization avoids dependence on batch or padding extent.
        z = self.norm(h.movedim(1, -1)).movedim(-1, 1)
        return (h + self.mix(self.spatial(z * valid))) * valid


class Net(nn.Module):
    """A 31 x 31 receptive field with no downsampling of the surface grid."""

    def __init__(self, width=48):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(21, width, 1), nn.SiLU())
        self.blocks = nn.ModuleList(Block(width, d) for d in (1, 2, 4, 4, 2, 1, 1))
        self.head = nn.Sequential(
            nn.Conv2d(width, width, 1), nn.SiLU(), nn.Conv2d(width, 2, 1)
        )

    def forward(self, x):
        valid = x[:, 20:21] > 0.5
        h = self.stem(x.masked_fill(~valid, 0)) * valid
        for block in self.blocks:
            h = block(h, valid)
        logits, offsets = (self.head(h) * valid).unbind(1)
        return logits, offsets


def loss(
    logits, offsets, labels, target_offsets=None, *, pos_weight=1.0, offset_weight=0.25
):
    """Masked weighted BCE plus optional Huber regression on finite targets.

    Labels are -1 (unknown), 0 or 1. A finite offset can provide supervision
    even where the switch label is unknown. Empty masks yield differentiable zero.
    pos_weight should be estimated only on the training split.
    """
    if not logits.shape == offsets.shape == labels.shape:
        raise ValueError("logits, offsets and labels must share shape B,H,W")
    known = (labels == 0) | (labels == 1)
    binary = F.binary_cross_entropy_with_logits(
        logits.float(),
        labels.masked_fill(~known, 0).float(),
        pos_weight=torch.as_tensor(
            pos_weight, dtype=torch.float32, device=logits.device
        ),
        reduction="none",
    )
    total = (binary * known).sum() / known.sum().clamp_min(1)
    if target_offsets is not None:
        if target_offsets.shape != offsets.shape:
            raise ValueError("target_offsets must share shape B,H,W")
        use = torch.isfinite(target_offsets)
        error = F.smooth_l1_loss(
            offsets.float(),
            target_offsets.masked_fill(~use, 0).float(),
            reduction="none",
        )
        total = total + offset_weight * (error * use).sum() / use.sum().clamp_min(1)
    return total


def smoke():
    """Check tensor plumbing and optimization on invented ramps, no scan data."""
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with torch.device("cpu"):
        net = Net()
        x = torch.zeros(4, 21, 23, 33)
        col = torch.linspace(-1, 1, x.shape[-1])
        sign = torch.tensor([-1, 1, -1, 1])[:, None, None]
        phase = sign * (3 * col).tanh() * 3
        phase = phase.expand(-1, x.shape[2], -1)
        t = torch.arange(-8, 9)[None, :, None, None]
        ct = torch.exp(-0.5 * (t - phase[:, None]).square())
        x[:, :17] = (ct - ct.mean(1, keepdim=True)) / ct.std(1, keepdim=True)
        x[:, 20] = 1
        x[:, 20, :3] = 0
        valid = x[:, 20].bool()
        labels = (phase.abs() < 1.7).long().masked_fill(~valid, -1)
        target = phase.masked_fill(~valid, torch.nan)
        a, b = net(x)
        assert a.shape == b.shape == labels.shape
        dirty = x.clone()
        dirty[:, :20, :3] = torch.nan
        for clean, padded in zip((a, b), net(dirty)):
            torch.testing.assert_close(clean, padded)
            assert not padded[~valid].count_nonzero()
        unknown = torch.full_like(labels, -1)
        empty = loss(a, b, unknown, torch.full_like(target, torch.nan))
        assert empty.item() == 0
        empty.backward()
        assert all(
            p.grad is None or not p.grad.count_nonzero() for p in net.parameters()
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for step in range(12):
            opt.zero_grad(set_to_none=True)
            value = loss(*net(x), labels, target, pos_weight=4)
            if step == 0:
                start = value.item()
            value.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        assert value.item() < start
        print(
            f"CPU smoke passed | {sum(p.numel() for p in net.parameters()):,} parameters"
            f" | synthetic loss {start:.4f} -> {value.item():.4f}"
        )


if __name__ == "__main__":
    smoke()
