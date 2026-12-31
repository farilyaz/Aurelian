"""Run against mounted public sources on a remote Linux CPU host. No account APIs."""

import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import zarr, tifffile
from register import NATIVE, SPLITS, DOC, locate, checked_read, calibrate
from project import project, SIDE
from train_ink import validate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def open_level(path):
    return zarr.open_array(str(path), mode="r")


def mesh_grid(root, key):
    folder = root / key
    grid = np.stack([tifffile.imread(folder / (a + ".tif")) for a in "xyz"], axis=-1)
    if (folder / "mask.tif").is_file():
        grid[tifffile.imread(folder / "mask.tif") == 0] = -1
    return grid


def crop(raw, mesh, labels, mask, approval, rc, reg):
    if not reg["passed"]:
        raise ValueError("registration failed")
    if (
        labels.shape != mask.shape
        or labels.shape[0] != 28
        or approval.shape != labels.shape[1:]
    ):
        raise ValueError("canvas shape")
    canvas = np.array(labels.shape[1:])
    lo = np.maximum(0, np.array(rc) - 64)
    hi = np.minimum(canvas, np.array(rc) + 64)
    if (hi <= lo).any():
        raise ValueError("site outside canvas")
    l = checked_read(labels, [14, *lo], [15, *hi])[0]
    m = checked_read(mask, [14, *lo], [15, *hi])[0]
    allow = checked_read(approval, lo, hi)
    for arr in (l, m, allow):
        if not np.isin(arr, [0, 1, 255]).all():
            raise ValueError("inspect label encoding")
    sites = np.argwhere((m > 0) & (allow > 0))
    if len(sites) == 0:
        raise ValueError("no reviewed sites")
    xyz, n, k = locate(mesh, np.vstack((rc, sites + lo)), canvas)
    if not k[0]:
        raise ValueError("bad crop center")
    # Label at render plane 14. Resolve half-step versus integer center using registration.
    n *= reg["sign"]
    xyz += n * (14 - reg["center"])
    origin = np.rint(xyz[0, ::-1]).astype(int) - SIDE // 2
    bags, blank = project(
        origin, xyz[1:], n[1:], (l[tuple(sites.T)] > 0).astype(int), k[1:], k[1:]
    )
    if len(bags) + len(blank) == 0:
        raise ValueError("no usable sites")
    a = checked_read(raw, origin, origin + SIDE)
    if a.dtype != np.uint8 or a.std() < 1:
        raise ValueError("empty or non-native input")
    return origin.tolist(), dict(raw=a, bags=bags, blank=blank)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("s3", type=Path, help="read-only mount of open-data bucket")
    cli.add_argument("out", type=Path)
    cli.add_argument(
        "--segments", nargs="+", choices=list(NATIVE), default=list(NATIVE)
    )
    cli.add_argument("--hf", type=Path, help="read-only scrollprize/datasets mount")
    cli.add_argument(
        "--review", type=Path, help="directory of reviewed masks and sites.json"
    )
    args = cli.parse_args()
    if sys.platform != "linux":
        raise SystemExit("Run preparation on a remote Linux host only.")
    if bool(args.hf) != bool(args.review):
        cli.error("supply both --hf and --review for export")
    execute(args)


def execute(args):
    raw = open_level(args.s3 / DOC["raw"] / "0")
    if list(raw.shape) != DOC["metadata"]["shape"] or raw.dtype != np.uint8:
        raise ValueError("wrong raw volume")
    args.out.mkdir(exist_ok=False)
    rows = []
    for segment in args.segments:
        entry = NATIVE[segment]
        render = open_level(args.s3 / entry["surface"] / "0")
        if list(render.shape) != entry["inklabels_shape"]:
            raise ValueError("wrong render")
        meshes = {k: mesh_grid(args.s3, k) for k in entry["meshes"]}
        result = calibrate(raw, render, meshes)
        report = args.out / (segment + ".json")
        report.write_text(json.dumps(result, indent=2) + "\n")
        print(segment, result["passed"], result["verification"], flush=True)
        if not args.review:
            continue
        if not result["passed"]:
            raise ValueError("cannot export ambiguous registration")
        review = json.loads((args.review / "sites.json").read_text())[segment]
        if review["registration_sha256"] != sha(report):
            raise ValueError("review did not match current registration")
        maskfile = args.review / (segment + ".npy")
        approval = np.load(maskfile, mmap_mode="r", allow_pickle=False)
        approval_hash = sha(maskfile)
        labels, mask = [
            open_level(args.hf / Path(entry[f]).parent)
            for f in ("inklabels", "supervision_mask")
        ]
        if labels.shape != render.shape or entry["validation_mask"] is not None:
            raise ValueError("check source masks")
        for rc in review["sites"]:
            if len(rc) != 2 or any(
                type(v) != int or not 0 <= v < d for v, d in zip(rc, labels.shape[1:])
            ):
                raise ValueError("site")
            origin, arrays = crop(
                raw, meshes[result["mesh"]], labels, mask, approval, rc, result
            )
            file = args.out / f"{segment}-{rc[0]}-{rc[1]}.npz"
            with file.open("xb") as out:
                np.savez(out, **arrays)
            rows.append(
                dict(
                    segment=segment,
                    split=SPLITS[segment],
                    volume="20250728140407",
                    origin_zyx=origin,
                    rc=rc,
                    file=file.name,
                    sha256=sha(file),
                    mesh=result["mesh"],
                    center=result["center"],
                    sign=result["sign"],
                    registration_checked=True,
                    bag_layout="center-first",
                    registration_sha256=sha(report),
                    approval_sha256=approval_hash,
                    labels=entry["inklabels"],
                    supervision=entry["supervision_mask"],
                    card_sha256=DOC["sha256"],
                    positives=len(arrays["bags"]),
                    blanks=len(arrays["blank"]),
                )
            )
    if args.review:
        validate(rows)
        (args.out / "manifest.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )


if __name__ == "__main__":
    main()
