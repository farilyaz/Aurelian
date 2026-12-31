"""Prepare an evaluation-only PHerc1667 sample from official aligned labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from project import SIDE
from register import DOC, checked_read, locate, sample
from sources import hf
from transfer_native_http import HttpReader, array, mesh, restore, save_records

SCROLL = "PHerc1667"
VOLUME = "20251217075048"
RAW = f"{SCROLL}/volumes/{VOLUME}-2.399um-0.2m-78keV-masked.zarr/"
ENTRIES = {
    r["name"].split("-")[-1]: r
    for r in DOC["entries"]
    if r["group"].startswith(SCROLL + "/")
}
SEGMENTS = ("w029", "w031", "w023")
INSPECT = 120
STRIDE = 4


def registration(raw, render, grids, workers):
    """Choose mapping from held-out intensity profiles without inspecting labels."""
    center = render.shape[0] // 2
    if render.shape[0] != 109:
        raise ValueError("unexpected render depth")
    offsets = np.arange(-12, 13)
    canvas = render.shape[1:]
    rng = np.random.default_rng(1667)
    perm = rng.permutation(30**2)
    xy = np.column_stack(np.unravel_index(perm, (30, 30))) + rng.random((len(perm), 2))
    rc = (xy * canvas / 30).astype(int)
    candidates = {name: locate(grid, rc, canvas) for name, grid in grids.items()}

    def get(k):
        r, c = rc[k]
        if not all(g[2][k] for g in candidates.values()):
            return None
        try:
            published = checked_read(
                render, [center - 12, r, c], [center + 13, r + 1, c + 1]
            )[:, 0, 0]
            if published.std() < 3:
                return None
            values = {}
            for name, (xyz, normals, _) in candidates.items():
                raw_vals = sample(raw, xyz[k] + offsets[:, None] * normals[k])
                values[(name, 1)] = raw_vals
                values[(name, -1)] = raw_vals[::-1]
        except ValueError as error:
            if "missing chunk" in str(error):
                return None
            raise
        return published, values

    observed = []
    estimates = {(name, sign): [] for name in grids for sign in (-1, 1)}
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(rc), workers):
            for item in pool.map(get, range(start, min(start + workers, len(rc)))):
                if item is None:
                    continue
                image, values = item
                observed.append(image)
                for k, v in values.items():
                    estimates[k].append(v)
                if len(observed) == 2 * INSPECT:
                    break
            if len(observed) == 2 * INSPECT:
                break
    if len(observed) != 2 * INSPECT:
        raise ValueError("insufficient registration profiles")
    ref = np.array(observed, dtype=float)
    predictions = {k: np.array(v, dtype=float) for k, v in estimates.items()}

    def corr(observed, predicted):
        a = observed - observed.mean(1, keepdims=True)
        b = predicted - predicted.mean(1, keepdims=True)
        return (a * b).sum(1) / np.maximum(
            1e-9, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        )

    ranks = sorted(
        [
            (float(np.median(corr(ref[:INSPECT], v[:INSPECT]))), k)
            for k, v in predictions.items()
        ],
        reverse=True,
    )
    median, (key, sign) = ranks[0]
    held = corr(ref[INSPECT:], predictions[(key, sign)][INSPECT:])
    gap = median - ranks[1][0]
    stat = dict(
        mesh=key,
        sign=sign,
        select_median=median,
        gap=gap,
        median=float(np.median(held)),
        p10=float(np.percentile(held, 10)),
        test_profiles=len(held),
    )
    stat["passed"] = bool(stat["median"] >= 0.95 and stat["p10"] >= 0.8 and gap >= 0.01)
    return stat


def records(raw, lab, sup, grid, canvas, limit, previous, val=None):
    rng = np.random.default_rng(318)
    height, width = lab.shape[1:]
    block = 128
    count = 0
    cells = list(np.ndindex(height // block, width // block))

    def supervised_tile(idx):
        r, c = np.array(cells[idx]) * block
        lo = [10, r, c]
        hi = [11, r + block, c + block]
        try:
            # Villa selects the validation mask for labeled validation
            # patches and the supervision mask for the other patches.
            s = checked_read(val if val is not None else sup, lo, hi)[0]
            sites = np.argwhere(s[32:96, 32:96] > 0) + 32
            if len(sites) < 64:
                return None
            y = checked_read(lab, lo, hi)[0]
        except ValueError as exc:
            if "missing chunk" in str(exc):
                return None
            raise
        if not np.isin(s, [0, 1, 255]).all() or not np.isin(y, [0, 1, 255]).all():
            raise ValueError("unexpected label encoding")
        return r, c, y, sites

    def tiles():
        permutation = rng.permutation(len(cells))
        with ThreadPoolExecutor(12) as pool:
            for start in range(0, len(permutation), 48):
                for tile in pool.map(supervised_tile, permutation[start : start + 48]):
                    if tile is not None:
                        yield tile

    for r, c, y, sites in tiles():
        rc = sites[rng.choice(len(sites), min(len(sites), 512), replace=False)]
        original = (np.vstack(([r + 64, c + 64], rc + [r, c])) + 0.5) * STRIDE - 0.5
        xyz, _, valid = locate(grid, original, canvas)
        if not valid[0]:
            continue
        coarse = (xyz[:, ::-1] - (STRIDE - 1) / 2) / STRIDE
        origin = np.rint(coarse[0]).astype(int) - SIDE // 2
        if (origin < 0).any() or (origin + SIDE > raw.shape).any():
            continue
        if any(np.max(np.abs(origin - o)) < 192 for o in previous):
            continue
        rel = np.rint(coarse[1:]).astype(int) - origin
        keep = valid[1:] & ((rel >= 0) & (rel < SIDE)).all(1)
        flat = np.ravel_multi_index(rel[keep].T, (SIDE,) * 3)
        tags = y[tuple(rc[keep].T)] > 0
        pos, neg = np.unique(flat[tags]), np.unique(flat[~tags])
        conflict = np.intersect1d(pos, neg)
        pos, neg = np.setdiff1d(pos, conflict), np.setdiff1d(neg, conflict)
        if len(pos) + len(neg) < 64:
            continue
        try:
            cube = checked_read(raw, origin, origin + SIDE)
        except ValueError as exc:
            if "missing chunk" in str(exc):
                continue
            raise
        if cube.dtype != np.uint8 or cube.std() < 1:
            continue
        yield origin, cube, pos, neg
        previous.append(origin)
        count += 1
        if count >= limit:
            return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=10, choices=range(1, 17))
    p.add_argument("--crops", type=int, default=16, choices=range(4, 33))
    p.add_argument("--segments", nargs="+", choices=SEGMENTS, default=SEGMENTS[:2])
    p.add_argument("--max-gib", type=float, default=8)
    p.add_argument("--reuse-registration", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--label-index", type=Path, help="metadata-derived aliases for identical mask chunks")
    a = p.parse_args()
    if (
        sys.platform != "linux"
        or not 0 < a.max_gib <= 12
        or len(set(a.segments)) != len(a.segments)
    ):
        p.error("remote Linux and bounded unique segments required")
    ledger, past = restore(a.out, VOLUME, a.segments, a.resume)
    required_regions = min(2, len(a.segments))
    rd = HttpReader(int(a.max_gib * 2**30), a.label_index)
    base = DOC["s3"] + RAW
    raw0, raw2 = (array(rd, base + str(level) + "/") for level in (0, 2))
    if any(t.dtype != np.uint8 for t in (raw0, raw2)) or np.any(
        abs(np.array(raw0.shape) - 4 * np.array(raw2.shape)) >= 4
    ):
        raise ValueError("unexpected PHerc1667 CT pyramid")
    for seg in a.segments:
        seen = {r["segment"] for r in ledger}
        if seg not in seen and len(seen) >= required_regions and all(
            sum(r[k] for r in ledger) > 0 for k in ("positives", "blanks")
        ):
            break
        left = a.crops - sum(row["segment"] == seg for row in ledger)
        if left <= 0:
            continue
        proof = a.out / (seg + ".json")
        entry = ENTRIES[seg]
        render = array(rd, DOC["s3"] + entry["surface"] + "0/")
        group = entry["group"]
        prefix = group.split("/")[-1].split("-")[0]
        meshes = {
            variant: mesh(
                rd, f"{group}/mesh/{prefix}-on-{VOLUME}-2.399um{suffix}.tifxyz/"
            )
            for variant, suffix in (("plain", ""), ("t2", "-t2"))
        }
        try:
            saved = (
                a.reuse_registration / (seg + ".json") if a.reuse_registration else None
            )
            reg = (
                json.loads(proof.read_text())
                if proof.is_file()
                else json.loads(saved.read_text())
                if saved and saved.is_file()
                else registration(raw0, render, meshes, a.workers)
            )
        except ValueError as error:
            if "insufficient registration profiles" not in str(error):
                raise
            print(seg, "excluded", error, flush=True)
            continue
        if not proof.is_file():
            proof.write_text(json.dumps(reg, indent=2) + "\n")
        print("Registration", seg, reg, rd.used, flush=True)
        if not reg["passed"]:
            continue

        def asset(key):
            return (
                array(rd, hf + entry[key].removesuffix(".zarray"))
                if entry[key]
                else None
            )

        lab, sup, val = (
            asset(k) for k in ("inklabels", "supervision_mask", "validation_mask")
        )
        if (
            lab.shape != sup.shape
            or (val is not None and lab.shape != val.shape)
            or lab.shape[0] != 21
            or not np.array_equal(np.array(lab.shape[1:]) * 4, render.shape[1:])
        ):
            raise ValueError("labels do not match pooled surface")
        for origin, cube, pos, neg in records(
            raw2, lab, sup, meshes[reg["mesh"]], render.shape[1:], left, past, val
        ):
            path = a.out / f"{seg}-{len(ledger):04}.npz"
            np.savez(path, raw=cube, bags=pos[:, None], blank=neg)
            ledger.append(
                dict(
                    volume=VOLUME,
                    segment=seg,
                    split="external",
                    bag_layout="center-first",
                    origin_zyx=origin.tolist(),
                    file=path.name,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    registration_sha256=hashlib.sha256(proof.read_bytes()).hexdigest(),
                    positives=len(pos),
                    blanks=len(neg),
                )
            )
            save_records(a.out, ledger)
            print(seg, "crop", len(ledger), len(pos), len(neg), flush=True)
    if len({row["segment"] for row in ledger}) < required_regions or not all(
        sum(r[k] for r in ledger) > 0 for k in ("positives", "blanks")
    ):
        raise ValueError("need two registered test segments with both classes")
    (a.out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ledger))
    print("PHERC1667_DONE", len(ledger), rd.used, flush=True)


if __name__ == "__main__":
    main()
