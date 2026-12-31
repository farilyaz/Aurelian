"""Bounded ZYX stream. Same global anchors as infer.py for blend and core."""

from itertools import product, islice
from pathlib import Path
import argparse, math, json, time, hashlib, shutil
import numpy as np
import torch
from infer import SIDE, InkNet, workload, starts

PLANES = 72
FORMATS = {"f32": "<f4", "f16": "<f2", "u8": "u1"}


def layout(n, lo, hi, mode):
    positions = (
        starts(n)
        if mode != "sparse"
        else sorted(set(range(0, n - SIDE + 1, SIDE)) | {n - SIDE})
    )
    cuts = [0] + [(i + j + SIDE) // 2 for i, j in zip(positions, positions[1:])] + [n]
    spans = []
    for k, i in enumerate(positions):
        a, b = (i, i + SIDE) if mode == "blend" else cuts[k : k + 2]
        if a < hi and b > lo:
            spans.append((i, max(a, lo), min(b, hi)))
    return spans


def blocks(spans, lo, hi, block):
    for a in range(lo, hi, block):
        b = min(a + block, hi)
        yield a, b, [(i, max(a, m), min(b, n)) for i, m, n in spans if m < b and n > a]


def plan(
    shape, roi, mode="blend", block=288, batch=1, fmt="f32", chunks=(128, 128, 128)
):
    if (
        mode not in ("blend", "core", "sparse")
        or fmt not in FORMATS
        or block < 1
        or batch < 1
        or len(chunks) != 3
        or min(chunks) < 1
    ):
        raise ValueError("invalid configuration")
    _, ref = workload(shape, roi)
    axes = [layout(d, *r, mode) for d, r in zip(shape, roi)]
    parts = [list(blocks(ax, *r, block)) for ax, r in zip(axes[1:], roi[1:])]
    per_axis = [[a[0] for a in axes[0]]] + [
        [i for _, _, spans in group for i, _, _ in spans] for group in parts
    ]
    calls = math.prod(map(len, per_axis))
    forwards = len(axes[0]) * sum(
        math.ceil(len(y[2]) * len(x[2]) / batch) for y, x in product(*parts)
    )
    raw_chunks = [
        [range(i // c, (i + SIDE - 1) // c + 1) for i in ids]
        for ids, c in zip(per_axis, chunks)
    ]
    unique = math.prod(len({n for r in rr for n in r}) for rr in raw_chunks)
    cold = math.prod(sum(map(len, rr)) for rr in raw_chunks)
    extent = ref["extent"]
    out_chunks = [min(a, b) for a, b in zip(extent, (PLANES, block, block))]
    writes = math.prod(math.ceil(n / k) for n, k in zip(extent, out_chunks))
    width = np.dtype(FORMATS[fmt]).itemsize
    acc = 3 * math.prod(out_chunks) * 4
    # Three live z blocks at most. Reserve for encoding, staging, activations and codec buffers.
    provision = (
        acc
        + math.prod(out_chunks) * 12
        + batch * (192 * 2**20)
        + 512 * 2**20
        + 2 * math.prod(chunks)
    )
    return dict(
        mode=mode,
        fmt=fmt,
        block=block,
        batch=batch,
        roi=roi,
        extent=extent,
        reference_tiles=ref["tiles"],
        unique_tiles=math.prod(map(len, axes)),
        executed_tiles=calls,
        batches=forwards,
        input_tile_bytes=calls * SIDE**3,
        unique_source_chunks=unique,
        unique_source_bytes=unique * math.prod(chunks),
        uncached_source_bytes=cold * math.prod(chunks),
        source_chunks=list(chunks),
        read_bounds=[[min(ids), max(ids) + SIDE] for ids in per_axis],
        output_bytes=math.prod(extent) * width,
        output_chunks=out_chunks,
        output_writes=writes,
        padded_output_bytes=writes * math.prod(out_chunks) * width,
        accumulator_bound_bytes=acc,
        ram_planning_bytes=provision,
        mac_per_tile=macs(),
        mac_total=calls * macs(),
    )


def macs():
    # Conv3d only, one multiply-accumulate per kernel element. Downsampling is exact at 96.
    return sum(
        (SIDE // d) ** 3 * a * b * k**3
        for d, a, b, k in [
            (1, 1, 4, 3),
            (2, 4, 12, 3),
            (2, 12, 12, 3),
            (4, 12, 24, 3),
            (4, 24, 24, 3),
            (8, 24, 40, 3),
            (8, 40, 40, 3),
            (8, 40, 24, 3),
            (4, 48, 12, 3),
            (2, 24, 4, 3),
            (1, 8, 4, 3),
            (1, 4, 1, 1),
        ]
    )


def encode(arr, fmt):
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite accumulation")
    if fmt == "u8":
        return np.rint(np.clip(arr, 0, 1) * 255).astype("u1")
    return arr.astype(FORMATS[fmt], copy=False)


def batch_groups(iterator, n):
    while current := list(islice(iterator, n)):
        yield current


@torch.inference_mode()
def run(model, src, out, settings, device="cpu"):
    roi = settings["roi"]
    mode = settings["mode"]
    block = settings["block"]
    if (
        src.dtype != np.uint8
        or list(out.shape) != settings["extent"]
        or out.dtype != np.dtype(FORMATS[settings["fmt"]])
    ):
        raise ValueError("array mismatch")
    axes = [layout(d, *r, mode) for d, r in zip(src.shape, roi)]
    w = np.maximum(0.02, np.hanning(SIDE)).astype("f4")
    weight = w[:, None, None] * w[None, :, None] * w[None, None, :]
    sums = []
    for n, axis in zip(src.shape, axes):
        s = np.zeros(n, "f4")
        for i, _, _ in axis:
            s[i : i + SIDE] += w
        sums.append(s)
    model.eval()
    calls = writes = peak = 0
    z0, z1 = roi[0]
    for ypart, xpart in product(
        *[blocks(axis, *r, block) for axis, r in zip(axes[1:], roi[1:])]
    ):
        y0, y1, ys = ypart
        x0, x1, xs = xpart
        buffers = {}

        def flush(before):
            nonlocal writes
            for z in sorted(list(buffers)):
                hi = min(z1, z + PLANES)
                if hi > before:
                    break
                out[
                    z - z0 : hi - z0,
                    y0 - roi[1][0] : y1 - roi[1][0],
                    x0 - roi[2][0] : x1 - roi[2][0],
                ] = encode(buffers.pop(z), settings["fmt"])
                writes += 1

        for iz, za, zb in axes[0]:
            flush(za)
            for group in batch_groups(product(ys, xs), settings["batch"]):
                cubes = np.empty((len(group), 1, SIDE, SIDE, SIDE), "u1")
                for j, ((iy, _, _), (ix, _, _)) in enumerate(group):
                    cubes[j, 0] = src[iz : iz + SIDE, iy : iy + SIDE, ix : ix + SIDE]
                predictions = (
                    model(torch.from_numpy(cubes).to(device)).sigmoid().cpu().numpy()
                )
                calls += len(group)
                for pred, ((iy, ya, yb), (ix, xa, xb)) in zip(predictions, group):
                    for z in range(z0 + (za - z0) // PLANES * PLANES, zb, PLANES):
                        a, b = max(z, za), min(z + PLANES, zb)
                        if z not in buffers:
                            buffers[z] = np.zeros(
                                (min(PLANES, z1 - z), y1 - y0, x1 - x0), "f4"
                            )
                        peak = max(peak, sum(v.nbytes for v in buffers.values()))
                        sl = np.s_[
                            a - iz : b - iz, ya - iy : yb - iy, xa - ix : xb - ix
                        ]
                        target = buffers[z][
                            a - z : b - z, ya - y0 : yb - y0, xa - x0 : xb - x0
                        ]
                        if mode == "blend":
                            norm = (
                                sums[0][a:b, None, None]
                                * sums[1][None, ya:yb, None]
                                * sums[2][None, None, xa:xb]
                            )
                            target += (weight[sl] * pred[sl]) / norm
                        else:
                            target[:] = pred[sl]
        flush(z1)
    if (
        writes != settings["output_writes"]
        or calls != settings["executed_tiles"]
        or peak > settings["accumulator_bound_bytes"]
    ):
        raise RuntimeError("stream accounting mismatch")
    return dict(tiles=calls, writes=writes, peak_accumulator_bytes=peak)


def verify_source(src, settings):
    # The mounted source must supply every touched chunk. Zarr would otherwise invent zeros.
    key_ranges = [
        range(lo // d, (hi - 1) // d + 1)
        for (lo, hi), d in zip(settings["read_bounds"], src.chunks)
    ]
    for ijk in product(*key_ranges):
        key = src._chunk_key(ijk)
        if key not in src.chunk_store:
            raise ValueError(f"missing input chunk {key}")


def main():
    import zarr

    cli = argparse.ArgumentParser()
    for key in ("array", "checkpoint", "output"):
        cli.add_argument(key, type=Path)
    for key in "zyx":
        cli.add_argument("--" + key, nargs=2, type=int, required=key == "z")
    cli.add_argument("--um", type=float, required=True)
    cli.add_argument("--block", type=int, default=288)
    cli.add_argument("--batch", type=int, default=1)
    cli.add_argument("--mode", choices=["blend", "core", "sparse"], default="blend")
    cli.add_argument("--fmt", choices=list(FORMATS), default="f32")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--max-tiles", type=int, default=512)
    cli.add_argument("--max-output-gib", type=float, default=1)
    cli.add_argument("--max-ram-gib", type=float, default=2)
    cli.add_argument("--max-cold-gib", type=float, default=4)
    cli.add_argument("--cache-mib", type=int, default=128)
    cli.add_argument("--source-sha256", help="expected .zarray SHA-256")
    args = cli.parse_args()
    if not 0 <= args.cache_mib <= 4096:
        cli.error("invalid cache size")
    if not 0 < args.um * SIDE <= 2500:
        cli.error("invalid physical dimension")
    meta = hashlib.sha256((args.array / ".zarray").read_bytes()).hexdigest()
    if args.source_sha256 and args.source_sha256 != meta:
        cli.error("unexpected source metadata")
    store = zarr.DirectoryStore(str(args.array))
    if args.cache_mib:
        store = zarr.LRUStoreCache(store, max_size=args.cache_mib * 2**20)
    src = zarr.open_array(store, mode="r")
    if src.dtype != np.uint8:
        cli.error("expected uint8")
    roi = [args.z, args.y or [0, src.shape[1]], args.x or [0, src.shape[2]]]
    info = plan(src.shape, roi, args.mode, args.block, args.batch, args.fmt, src.chunks)
    info["source_metadata_sha256"] = meta
    info["cache_mib"] = args.cache_mib
    info["ram_planning_bytes"] += args.cache_mib * 2**20
    print(json.dumps(info, indent=2), flush=True)
    if not args.execute:
        return
    if not all(
        math.isfinite(v) and v > 0 for v in (args.max_ram_gib, args.max_output_gib)
    ):
        cli.error("invalid limits")
    if (
        info["executed_tiles"] > args.max_tiles
        or info["padded_output_bytes"] > args.max_output_gib * 2**30
        or info["ram_planning_bytes"] > args.max_ram_gib * 2**30
    ):
        cli.error("plan exceeds resource limits")
    if (
        shutil.disk_usage(args.output.parent).free
        < info["padded_output_bytes"] * 1.1 + 2**28
    ):
        cli.error("insufficient disk")
    if (
        not math.isfinite(args.max_cold_gib)
        or args.max_cold_gib <= 0
        or info["uncached_source_bytes"] > args.max_cold_gib * 2**30
    ):
        cli.error("cold read limit")
    if args.output.exists():
        cli.error("need new output path")
    verify_source(src, info)
    torch.set_num_threads(2)
    model = InkNet()
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(state["model"])
    out = zarr.open_array(
        str(args.output),
        mode="w-",
        shape=tuple(info["extent"]),
        chunks=tuple(info["output_chunks"]),
        dtype=FORMATS[args.fmt],
        compressor=None,
    )
    out.attrs.update(
        plan=info,
        complete=False,
        voxel_um=args.um,
        decode_divisor=255 if args.fmt == "u8" else 1,
        checkpoint=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    )
    start = time.monotonic()
    result = run(model.to(args.device), src, out, info, args.device)
    out.attrs.update(
        complete=True, elapsed_seconds=time.monotonic() - start, measured=result
    )
    print(result)


if __name__ == "__main__":
    main()
