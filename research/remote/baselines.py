"""CPU controls for a direct Paris4 manifest. See BASELINES.md for the freeze procedure."""

import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import paris
from compare import metrics
from train_ink import sample, validate

# One vector from each antipodal pair on a 3x3x3 lattice.
DIRS = np.array([p for p in itertools.product((-1, 0, 1), repeat=3) if p > (0, 0, 0)])
RADII = (1, 2, 4)


def features(raw, sites):
    """Sparse rotation-invariant contrasts and texture within the same cube."""
    sites = np.asarray(sites)
    radius = max(RADII)
    padded = np.pad(raw, radius, mode="reflect")
    coords = np.stack(np.unravel_index(sites, raw.shape), axis=1) + radius
    blocks = []
    for start in range(0, len(coords), 256):
        here = coords[start : start + 256]
        center = padded[tuple(here.T)].astype("f8")
        fields = [center / 255]

        def gather(delta):
            pos = here[:, None, :] + delta
            return padded[tuple(pos.transpose(2, 0, 1))].astype("f8")

        for r in RADII:
            offsets = np.indices((2 * r + 1,) * 3).reshape(3, -1).T - r
            hood = gather(offsets)
            mean, sd = hood.mean(1), hood.std(1)
            delta = center - mean
            fields.extend(
                [delta / (sd + 1), mean, sd, delta, (hood < center[:, None]).mean(1)]
            )
            plus, minus = gather(r * DIRS), gather(-r * DIRS)
            slope = np.abs(plus - minus) / 2
            bend = center[:, None] - (plus + minus) / 2
            for z in (slope, bend):
                fields.extend([z.min(1), z.mean(1), z.max(1), z.std(1)])
        blocks.append(np.stack(fields, axis=1))
    return np.concatenate(blocks)


def audit(rows, base):
    validate(rows)
    ids, paths, digests = set(), set(), set()
    for r in rows:
        if (
            r["volume"] != paris.VOL
            or r.get("bag_layout") != "center-first"
            or any(c % paris.SIDE for c in r["origin_zyx"])
        ):
            raise ValueError("expected direct gridded Paris4 cubes")
        for pid in r["point_ids"]:
            if type(pid) is not int or pid <= 0 or pid in ids:
                raise ValueError("invalid or repeated point id")
            ids.add(pid)
        path = (base / r["file"]).resolve()
        if (
            not path.is_relative_to(base.resolve())
            or path in paths
            or r["sha256"] in digests
        ):
            raise ValueError("unsafe or repeated cube")
        paths.add(path)
        digests.add(r["sha256"])


def data(rows, base, split, seen):
    xs, ys, groups = [], [], []
    for i, row in enumerate(rows):
        if row["split"] != split:
            continue
        cube, bags, neg = sample(base, row, "cpu")
        raw = cube[0, 0].numpy()
        digest = hashlib.sha256(raw.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError("duplicate raw cube")
        seen.add(digest)
        if (
            bags.shape[1] != 1
            or bags.dtype != torch.long
            or neg.dtype != torch.long
            or row["positives"] != len(bags)
            or row["blanks"] != len(neg)
            or len(row["point_ids"]) < len(bags) + len(neg)
        ):
            raise ValueError("bad site metadata")
        sites = np.concatenate([np.unique(bags.numpy()[:, 0]), neg.numpy()])
        if len(np.unique(sites)) != len(bags) + len(neg) or np.any(
            (sites < 0) | (sites >= raw.size)
        ):
            raise ValueError("duplicate, conflicting or invalid site")
        xs.append(features(raw, sites))
        ys.append((np.arange(len(sites)) < len(bags)).astype("i8"))
        groups.append(np.full(len(sites), i))
    if not xs or len(np.unique(np.concatenate(ys))) != 2:
        raise ValueError(f"need both classes in {split}")
    return tuple(np.concatenate(a) for a in (xs, ys, groups))


def fit(x, y):
    models = {}
    for name, cols in (("intensity_lr", 1), ("texture_lr", x.shape[1])):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(alpha=1.0, class_weight="balanced", max_iter=2000),
        )
        models[name] = (model.fit(x[:, :cols], y), cols)
    trees = ExtraTreesClassifier(
        n_estimators=128,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=1,
        random_state=731,
    )
    models["texture_trees"] = (trees.fit(x, y), x.shape[1])
    return models


def counts(y, g):
    return dict(
        sites=len(y),
        ink=int(y.sum()),
        blanks=int((1 - y).sum()),
        prevalence=float(y.mean()),
        crops=len(np.unique(g)),
        crops_with_ink=len(np.unique(g[y == 1])),
        crops_with_blanks=len(np.unique(g[y == 0])),
    )


def score(models, prior, x, y, g):
    scores = {
        "train_prior": np.full(len(y), prior),
        "intensity": x[:, 0],
        "contrast": x[:, 1],
    }
    for name, (model, n) in models.items():
        scores[name] = model.predict_proba(x[:, :n])[:, 1]
    weights = 1 / np.bincount(g)[g]
    result = {}
    for name, s in scores.items():
        result[name] = metrics(y, s) | dict(
            crop_balanced_ap=float(average_precision_score(y, s, sample_weight=weights))
        )
    return dict(counts=counts(y, g), metrics=result)


def fingerprint(blob):
    return hashlib.sha256(blob).hexdigest()


def identity(blob):
    root = Path(__file__).resolve().parent
    files = [
        "baselines.py",
        "compare.py",
        "train_ink.py",
        "paris.py",
        "ink.py",
        "sources.json",
    ]
    return dict(
        manifest_sha256=fingerprint(blob),
        files={f: fingerprint((root / f).read_bytes()) for f in files},
        python=platform.python_version(),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        torch=str(torch.__version__),
    )


def evaluate(manifest, split="val", freeze=None):
    if split not in {"val", "test"}:
        raise ValueError("unknown split")
    blob = manifest.read_bytes()
    run = identity(blob)
    if split == "test":
        if freeze is None:
            raise ValueError("test requires a previously frozen validation record")
        saved = json.loads(freeze.read_text())
        if saved.get("identity") != run or saved.get("split") != "val":
            raise ValueError("freeze mismatch")
    rows = [json.loads(s) for s in blob.splitlines()]
    audit(rows, manifest.parent)
    seen = set()
    with threadpool_limits(limits=1):
        train, y, g = data(rows, manifest.parent, "train", seen)
        models = fit(train, y)
        report = dict(
            identity=run,
            train=counts(y, g),
            split="val",
            val=score(models, y.mean(), *data(rows, manifest.parent, "val", seen)),
        )
        if split == "test":
            if report != saved:
                raise ValueError("validation replay mismatch")
            report.update(
                split="test",
                test=score(
                    models, y.mean(), *data(rows, manifest.parent, "test", seen)
                ),
            )
        elif freeze is not None:
            with freeze.open("x") as out:
                json.dump(report, out, indent=2, allow_nan=False)
                out.write("\n")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--split", choices=["val", "test"], default="val")
    cli.add_argument("--freeze", type=Path, help="create on val or verify before test")
    args = cli.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(args.manifest, args.split, args.freeze), indent=2, allow_nan=False
        )
    )
