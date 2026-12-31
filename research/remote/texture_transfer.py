"""CPU-only cross-scroll test of the frozen Paris4 texture logistic regression."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score

import paris
from baselines import features, fit
from compare import metrics
from register import DOC, NATIVE, calibrate
from sources import hf
from transfer_native_http import HttpReader, array, collect, mesh


def neighborhoods(raw, row):
    origin = np.asarray(row["level1_origin_zyx"])
    sites = np.fromiter(row["sites"], dtype=int)
    coords = np.stack(np.unravel_index(sites, (96,) * 3), axis=-1)
    delta = np.indices((9,) * 3).reshape(3, -1).T - 4
    nearby = np.abs(coords[:, None] + delta)
    nearby = np.minimum(nearby, 190 - nearby)
    points = np.unique(nearby.reshape(-1, 3), axis=0)
    cube = np.zeros((96,) * 3, np.uint8)
    base = points * 2 + origin
    for i in range(0, len(base), 2048):
        q = base[i : i + 2048]
        # Zarr vectorized indexing retrieves only intersecting source chunks.
        offsets = np.indices((2,) * 3).reshape(3, -1).T
        indices = (q[:, None] + offsets).reshape(-1, 3)
        values = raw.vindex[tuple(indices.T)].reshape(-1, 8)
        cube[tuple(points[i : i + 2048].T)] = np.rint(values.mean(axis=1)).astype("u1")
    return features(cube, sites), np.fromiter(row["sites"].values(), dtype=int)


def source_data(reader, workers):
    blob = reader.get(paris.LABEL)
    if hashlib.sha256(blob).hexdigest() != paris.SHA:
        raise ValueError("unexpected Paris4 annotations")
    rows, _ = paris.plan(paris.parse(json.loads(blob)), 2)
    import zarr
    from transfer_native_http import HttpStore

    class StrictStore(HttpStore):
        def __getitem__(self, key):
            try:
                return super().__getitem__(key)
            except KeyError as error:
                if key[0].isdigit():
                    raise ValueError(f"missing Paris4 chunk {key}") from error
                raise

    descriptor = reader.get(paris.URL + ".zarray")
    if hashlib.sha256(descriptor).hexdigest() != paris.DESCRIPTOR_SHA:
        raise ValueError("Paris4 metadata changed")
    raw = zarr.open_array(StrictStore(reader, paris.URL), mode="r")
    if raw.shape != paris.SHAPE or raw.dtype != np.uint8:
        raise ValueError("unexpected raw input")
    data = {"train": [], "val": []}
    with ThreadPoolExecutor(workers) as pool:
        for split in data:
            part = [r for r in rows if r["split"] == split]
            for i, value in enumerate(
                pool.map(lambda row: neighborhoods(raw, row), part), 1
            ):
                data[split].append(value)
                if i % 100 == 0 or i == len(part):
                    print("Paris4", split, i, len(part), reader.used, flush=True)
    return data


def report(blocks, threshold=None):
    sites = np.concatenate([y for _, y in blocks])
    pred = np.concatenate([p for p, _ in blocks])
    weights = np.concatenate([np.full(len(y), 1.0 / len(y)) for _, y in blocks])
    result = metrics(sites, pred)
    result["crop_balanced_ap"] = float(
        average_precision_score(sites, pred, sample_weight=weights)
    )
    result["crops"] = len(blocks)
    if threshold is not None:
        result["frozen_cut"] = threshold
        result["recall"] = float((pred[sites == 1] >= threshold).mean())
        result["false_positive_rate"] = float((pred[sites == 0] >= threshold).mean())
    return result


def target_data(reader, out, limit, workers):
    candidate = NATIVE["w041"]
    raw = array(reader, DOC["s3"] + DOC["raw"] + "0/")
    surface = array(reader, DOC["s3"] + candidate["surface"] + "0/")
    meshes = {name: mesh(reader, name) for name in candidate["meshes"]}
    reg = calibrate(raw, surface, meshes, workers=workers)
    (out / "registration.json").write_text(json.dumps(reg, indent=2))
    print("PHerc0139 registration", reg["verification"], reg["gap"], flush=True)
    if not reg["passed"]:
        raise ValueError("registration did not pass")
    lab, mask = (
        array(reader, hf + candidate[key].removesuffix(".zarray"))
        for key in ("inklabels", "supervision_mask")
    )
    if lab.shape != mask.shape or list(lab.shape) != candidate["inklabels_shape"]:
        raise ValueError("unexpected target labels")
    blocks, regions = [], []
    for origin, cube, pos, neg in collect(
        raw, lab, mask, meshes[reg["mesh"]], reg, limit, []
    ):
        sites = np.concatenate([pos.ravel(), neg])
        blocks.append(
            (features(cube, sites), (np.arange(len(sites)) < len(pos)).astype(int))
        )
        regions.append(
            {"origin_zyx": origin.tolist(), "ink": len(pos), "blank": len(neg)}
        )
        print("PHerc0139 crop", len(blocks), regions[-1], flush=True)
    if len(blocks) != limit:
        raise ValueError("insufficient independent target crops")
    (out / "regions.json").write_text(json.dumps(regions, indent=2))
    return blocks


def save_blocks(path, blocks):
    np.savez(
        path,
        x=np.concatenate([x for x, y in blocks]),
        y=np.concatenate([y for x, y in blocks]),
        lengths=np.array([len(y) for x, y in blocks]),
    )


def load_blocks(path):
    with np.load(path, allow_pickle=False) as data:
        positions = np.cumsum(data["lengths"])[:-1]
        return list(zip(np.split(data["x"], positions), np.split(data["y"], positions)))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("stage", choices=["source", "target", "score"])
    cli.add_argument("--max-gib", type=float, default=14)
    cli.add_argument("--workers", type=int, default=12)
    cli.add_argument("--target-crops", type=int, default=8)
    args = cli.parse_args()
    if (
        sys.platform != "linux"
        or not 0 < args.max_gib <= 20
        or not 1 <= args.workers <= 16
        or not 4 <= args.target_crops <= 24
    ):
        cli.error("remote Linux only, bounded inputs")
    args.out.mkdir(exist_ok=True)
    if args.stage == "source":
        data = source_data(HttpReader(int(args.max_gib * 2**30)), args.workers)
        for split, blocks in data.items():
            save_blocks(args.out / (split + ".npz"), blocks)
    elif args.stage == "target":
        blocks = target_data(
            HttpReader(int(args.max_gib * 2**30)),
            args.out,
            args.target_crops,
            args.workers,
        )
        save_blocks(args.out / "target.npz", blocks)
    else:
        train = load_blocks(args.out / "train.npz")
        val = load_blocks(args.out / "val.npz")
        model, _ = fit(
            np.concatenate([x for x, _ in train]), np.concatenate([y for _, y in train])
        )["texture_lr"]
        val_result = report([(model.predict_proba(x)[:, 1], y) for x, y in val])
        if abs(val_result["ap"] - 0.4948716605542088) > 1e-6:
            raise ValueError(f"Paris4 reproduction mismatch: {val_result['ap']}")
        cut = val_result["validation_candidate_cut"]
        target = load_blocks(args.out / "target.npz")
        result = {
            "source": val_result,
            "target_texture_lr": report(
                [(model.predict_proba(x)[:, 1], y) for x, y in target], cut
            ),
            "target_intensity": report([(x[:, 0], y) for x, y in target]),
        }
        (args.out / "results.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
