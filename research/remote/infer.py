"""Crop-local CT scoring with globally anchored overlap weights. All ranges half open."""

import argparse, hashlib, itertools, json, math, time, shutil
from pathlib import Path
import numpy as np
import torch
from ink import InkNet, SIDE


def starts(n):
    if n < SIDE:
        raise ValueError("each input dimension must be at least 96")
    return sorted(set(range(0, n - SIDE + 1, 72)) | {n - SIDE})


def workload(shape, roi):
    if (
        len(shape) != 3
        or len(roi) != 3
        or any(not 0 <= a < b <= d for d, (a, b) in zip(shape, roi))
    ):
        raise ValueError("bad ROI")
    axes = [
        [i for i in starts(d) if i < hi and i + SIDE > lo]
        for d, (lo, hi) in zip(shape, roi)
    ]
    extent = [b - a for a, b in roi]
    return axes, dict(
        tiles=math.prod(map(len, axes)),
        output_bytes=4 * math.prod(extent),
        extent=extent,
        read_bounds=[[a[0], a[-1] + SIDE] for a in axes],
    )


@torch.inference_mode()
def predict(model, src, out, z0, z1, device="cpu", yx=None, fresh=False):
    roi = [(z0, z1), *(yx or [(0, n) for n in src.shape[1:]])]
    axes, plan = workload(src.shape, roi)
    if list(out.shape) != plan["extent"] or out.dtype != np.float32:
        raise ValueError("expected float32 ROI")
    if src.dtype != np.uint8:
        raise ValueError("expected raw uint8")
    w = np.maximum(0.02, np.hanning(SIDE)).astype("f4")
    weight = w[:, None, None] * w[None, :, None] * w[None, None, :]
    sums = []
    for n, idx in zip(src.shape, axes):
        s = np.zeros(n, "f4")
        for i in idx:
            s[i : i + SIDE] += w
        sums.append(s)
    if not fresh:
        out[:] = 0
    model.eval()
    zeros = None
    for origin in itertools.product(*axes):
        src_slice = tuple(slice(i, i + SIDE) for i in origin)
        cube = np.asarray(src[src_slice])
        empty = not cube.any()
        if empty and zeros is not None:
            values = zeros
        else:
            inp = torch.from_numpy(cube.copy())
            values = model(inp[None, None].to(device)).sigmoid()[0].cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("nonfinite prediction")
            if empty:
                zeros = values
        span = [(max(i, a), min(i + SIDE, b)) for i, (a, b) in zip(origin, roi)]
        local = tuple(slice(a - i, b - i) for i, (a, b) in zip(origin, span))
        sub = tuple(slice(a - lo, b - lo) for (lo, _), (a, b) in zip(roi, span))
        z, y, x = [s[a:b] for s, (a, b) in zip(sums, span)]
        norm = z[:, None, None] * y[None, :, None] * x[None, None, :]
        out[sub] = out[sub] + (weight[local] * values[local]) / norm


if __name__ == "__main__":
    import zarr

    cli = argparse.ArgumentParser()
    for key in ("array", "checkpoint", "output"):
        cli.add_argument(key)
    for key in "zyx":
        cli.add_argument("--" + key, nargs=2, type=int, required=key == "z")
    cli.add_argument("--um", required=True, type=float)
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    cli.add_argument("--plan", action="store_true")
    args = cli.parse_args()
    if not 0 < args.um * SIDE <= 2500:
        raise ValueError("invalid physical crop")
    src = zarr.open_array(args.array, mode="r")
    roi = [args.z, args.y or [0, src.shape[1]], args.x or [0, src.shape[2]]]
    _, plan = workload(src.shape, roi)
    if src.dtype != np.uint8:
        raise ValueError("expected uint8")
    print(json.dumps(plan), flush=True)
    if args.plan:
        raise SystemExit(0)
    if (
        shutil.disk_usage(Path(args.output).parent).free
        < plan["output_bytes"] + 64 * 2**20
    ):
        raise ValueError("insufficient output space")
    net = InkNet()
    net.load_state_dict(
        torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"]
    )
    out = zarr.open_array(
        args.output,
        mode="w-",
        shape=tuple(plan["extent"]),
        chunks=(96, 96, 96),
        dtype="f4",
        fill_value=0,
    )
    out.attrs.update(
        dict(
            z_start=args.z[0],
            roi_zyx=roi,
            voxel_um=args.um,
            complete=False,
            checkpoint_sha256=hashlib.sha256(
                Path(args.checkpoint).read_bytes()
            ).hexdigest(),
        )
    )
    start = time.monotonic()
    predict(net.to(args.device), src, out, *args.z, args.device, roi[1:], True)
    out.attrs.update(dict(complete=True, elapsed_seconds=time.monotonic() - start))
