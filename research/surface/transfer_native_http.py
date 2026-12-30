"""Bounded remote CPU preparation for two frozen PHerc0139 center-only tests."""

import argparse
from collections.abc import MutableMapping
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from threading import Lock
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import tifffile
import zarr

from register import DOC, NATIVE, SPLITS, calibrate, checked_read, locate
from sources import hf
from train_ink import validate


class HttpReader:
    def __init__(self, cap_bytes, label_index=None):
        self.cap_bytes = cap_bytes
        self.used = 0
        self.reserved = 0
        self.lock = Lock()
        self.label_lock = Lock()
        self.label_next = 0.0
        self.label_aliases = json.loads(label_index.read_text()) if label_index else {}
        for alias, canonical in self.label_aliases.items():
            aa, _, a = alias.rpartition("/")
            bb, _, b = canonical.rpartition("/")
            if aa != bb or any(
                len(key.split(".")) != 3 or not all(i.isdecimal() for i in key.split("."))
                for key in (a, b)
            ) or canonical in self.label_aliases:
                raise ValueError("invalid same-array label alias")

    def pace_labels(self):
        with self.label_lock:
            time.sleep(max(0, self.label_next - time.monotonic()))
            self.label_next = time.monotonic() + 0.7

    @lru_cache(maxsize=112)
    def get(self, url, limit=16 * 2**20):
        if url.startswith(hf):
            alias = self.label_aliases.get(url.removeprefix(hf))
            if alias:
                return self.get(hf + alias, limit)
        with self.lock:
            limit = min(limit, self.cap_bytes - self.used - self.reserved)
            if limit <= 1:
                raise ValueError("transfer limit")
            limit -= 1
            self.reserved += limit + 1
        consumed = 0
        try:
            for attempt in range(5):
                try:
                    if url.startswith(hf):
                        self.pace_labels()
                    with urlopen(url, timeout=30) as response:
                        blob = response.read(limit + 1)
                    break
                except HTTPError as error:
                    if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                        raise
                    if error.code == 429 and url.startswith(hf):
                        retry = error.headers.get("Retry-After", "")
                        delay = min(300, int(retry)) if retry.isdecimal() else 30 * (attempt + 1)
                        with self.label_lock:
                            self.label_next = max(self.label_next, time.monotonic() + delay)
                    else:
                        time.sleep(2**attempt)
            consumed = len(blob)
            if consumed > limit:
                raise ValueError("resource exceeds bounded read")
            return blob
        finally:
            with self.lock:
                self.reserved -= limit + 1
                self.used += consumed


class HttpStore(MutableMapping):
    def __init__(self, reader, root):
        self.reader = reader
        self.root = root
        self.absent = set()

    def __getitem__(self, key):
        if key in self.absent:
            raise KeyError(key)
        try:
            return self.reader.get(self.root + key)
        except HTTPError as exc:
            if exc.code not in (403, 404):
                raise
            self.absent.add(key)
            raise KeyError(key) from exc

    def __setitem__(self, key, value):
        raise TypeError("read only")

    def __delitem__(self, key):
        raise TypeError("read only")

    def __iter__(self):
        raise TypeError("explicit keys only")

    def __len__(self):
        raise TypeError("explicit keys only")


def array(reader, path):
    return zarr.open_array(HttpStore(reader, path), mode="r")


def mesh(reader, path):
    root = DOC["s3"] + path
    coordinates = [
        tifffile.imread(BytesIO(reader.get(root + axis + ".tif", limit=64 * 2**20)))
        for axis in "xyz"
    ]
    return np.stack(coordinates, axis=-1)


def restore(out, volume, segments, resume):
    out.mkdir(exist_ok=resume)
    if (out / "manifest.jsonl").exists():
        raise ValueError("dataset has already been finalized")
    partial = out / "records.partial.jsonl"
    rows = [json.loads(line) for line in partial.read_text().splitlines()] if partial.exists() else []
    prior = []
    for row in rows:
        if row["volume"] != volume or row["segment"] not in segments:
            raise ValueError("resume sources differ")
        if Path(row["file"]).name != row["file"]:
            raise ValueError("invalid crop path")
        record = out / row["file"]
        proof = out / (row["segment"] + ".json")
        if sha256(record.read_bytes()).hexdigest() != row["sha256"] or sha256(
            proof.read_bytes()
        ).hexdigest() != row["registration_sha256"]:
            raise ValueError("resumed crop or registration changed")
        prior.append(np.asarray(row["origin_zyx"]))
    return rows, prior


def save_records(out, rows):
    partial = out / "records.pending"
    partial.write_text("".join(json.dumps(row) + "\n" for row in rows))
    partial.replace(out / "records.partial.jsonl")


def collect(raw, lab, mask, grid, reg, limit, prior):
    rng = np.random.default_rng(20261229)
    h, w = lab.shape[1:]
    n = 128
    candidates = list(np.ndindex(h // n, w // n))
    yielded = 0

    def find_labels(index):
        r, c = np.array(candidates[index]) * n
        try:
            good = checked_read(mask, [14, r, c], [15, r + n, c + n])[0]
            sites = np.argwhere(good[32:96, 32:96] > 0) + 32
            if len(sites) < 64:
                return None
            ink = checked_read(lab, [14, r, c], [15, r + n, c + n])[0]
        except ValueError as exc:
            if "missing chunk" in str(exc):
                return None
            raise
        if not np.isin(good, [0, 1, 255]).all() or not np.isin(ink, [0, 1, 255]).all():
            raise ValueError("unrecognized label encoding")
        return r, c, ink, sites

    def tiles():
        order = rng.permutation(len(candidates))
        with ThreadPoolExecutor(8) as pool:
            for start in range(0, len(order), 32):
                for tile in pool.map(find_labels, order[start : start + 32]):
                    if tile is not None:
                        yield tile

    for r, c, ink, sites in tiles():
        rc = sites[rng.choice(len(sites), min(1024, len(sites)), replace=False)]
        xyz, normals, keep = locate(
            grid, np.vstack(([r + 64, c + 64], rc + [r, c])), (h, w)
        )
        if not keep[0]:
            continue
        xyz += normals * reg["sign"] * (14 - reg["center"])
        origin = np.rint(xyz[0, ::-1]).astype(int) - 48
        if np.any(origin < 0) or np.any(origin + 96 > raw.shape):
            continue
        if any(np.max(np.abs(origin - other)) < 192 for other in prior):
            continue
        relative = np.rint(xyz[1:, ::-1]).astype(int) - origin
        keep = keep[1:] & ((relative >= 0) & (relative < 96)).all(1)
        flat = np.ravel_multi_index(relative[keep].T, (96,) * 3)
        labels = ink[tuple(rc[keep].T)] > 0
        pos, neg = np.unique(flat[labels]), np.unique(flat[~labels])
        conflict = np.intersect1d(pos, neg)
        pos, neg = np.setdiff1d(pos, conflict), np.setdiff1d(neg, conflict)
        if not len(pos) + len(neg):
            continue
        block = checked_read(raw, origin, origin + 96)
        if block.dtype != np.uint8 or block.std() < 1:
            continue
        yield origin, block, pos.reshape(-1, 1), neg
        prior.append(origin)
        yielded += 1
        if yielded == limit:
            return


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--max-gib", required=True, type=float)
    cli.add_argument("--crops", type=int, default=24)
    cli.add_argument(
        "--segments", nargs="+", choices=list(SPLITS), default=["w041", "w044"]
    )
    cli.add_argument("--workers", type=int, choices=range(1, 17), default=1)
    cli.add_argument("--reuse-registration", type=Path)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--label-index", type=Path, help="metadata-derived aliases for identical mask chunks")
    cli.add_argument("--val-crops", type=int, default=None, choices=range(4, 65))
    args = cli.parse_args()
    if (
        sys.platform != "linux"
        or not 0 < args.max_gib <= 10
        or not 1 <= args.crops <= 64
    ):
        cli.error("remote Linux only, with bounded reads and crops")
    rows, prior = restore(args.out, "20250728140407", args.segments, args.resume)
    reader = HttpReader(int(args.max_gib * 2**30), args.label_index)
    raw_path = DOC["s3"] + DOC["raw"] + "0/"
    raw = array(reader, raw_path)
    if list(raw.shape) != DOC["metadata"]["shape"] or raw.dtype != np.uint8:
        raise ValueError("unexpected raw volume")
    if len(set(args.segments)) != len(args.segments):
        cli.error("duplicate segment")
    for segment in args.segments:
        limit = (args.val_crops or args.crops) if SPLITS[segment] == "val" else args.crops
        left = limit - sum(r["segment"] == segment for r in rows)
        if left <= 0:
            continue
        report = args.out / (segment + ".json")
        entry = NATIVE[segment]
        surface = array(reader, DOC["s3"] + entry["surface"] + "0/")
        meshes = {name: mesh(reader, name) for name in entry["meshes"]}
        previous = (
            args.reuse_registration / (segment + ".json")
            if args.reuse_registration
            else None
        )
        result = (
            json.loads(report.read_text())
            if report.is_file()
            else json.loads(previous.read_text())
            if previous and previous.is_file()
            else calibrate(raw, surface, meshes, workers=args.workers)
        )
        if not report.is_file():
            report.write_text(json.dumps(result, indent=2))
        print(segment, result["verification"], result["gap"], reader.used, flush=True)
        if not result["passed"]:
            print(segment, "excluded: uncertain registration", flush=True)
            continue
        lab, mask = (
            array(reader, hf + entry[key].removesuffix(".zarray"))
            for key in ("inklabels", "supervision_mask")
        )
        if lab.shape != mask.shape or list(lab.shape) != entry["inklabels_shape"]:
            raise ValueError("unexpected target canvas")
        for origin, block, pos, neg in collect(
            raw,
            lab,
            mask,
            meshes[result["mesh"]],
            result,
            left,
            prior,
        ):
            filename = f"{segment}-{len(rows):04}.npz"
            record = args.out / filename
            np.savez(record, raw=block, bags=pos, blank=neg)
            rows.append(
                dict(
                    segment=segment,
                    split=SPLITS[segment],
                    volume="20250728140407",
                    registration_checked=True,
                    registration_sha256=sha256(report.read_bytes()).hexdigest(),
                    mesh=result["mesh"],
                    bag_layout="center-first",
                    origin_zyx=origin.tolist(),
                    sha256=sha256(record.read_bytes()).hexdigest(),
                    file=filename,
                    positives=len(pos),
                    blanks=len(neg),
                )
            )
            save_records(args.out, rows)
        print(segment, "total crops", len(rows), "bytes", reader.used, flush=True)
    # Registration and disjointness checks precede manifest export.
    validate(rows, require_train=False)
    (args.out / "manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )


if __name__ == "__main__":
    main()
