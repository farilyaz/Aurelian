"""Score frozen ink models and matched controls on the untouched PHerc1667 test."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
import torch

from baselines import features, fit
from prepare_1667 import SEGMENTS, VOLUME
from train_ink import InkNet, sample, validate


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def records(path, rows, nets=None):
    for row in rows:
        raw, positive, blank = sample(path.parent, row, "cpu")
        pos = positive[:, 0].unique()
        if (
            positive.shape[1] != 1
            or len(pos) != len(positive)
            or len(pos) != row["positives"]
            or len(blank) != row["blanks"]
        ):
            raise ValueError("non-unique centers or incorrect label counts")
        indices = torch.cat([pos, blank])
        truth = np.arange(len(indices)) < len(pos)
        f = features(raw[0, 0].numpy(), indices.numpy())
        p = {}
        if nets:
            with torch.inference_mode():
                for name, model in nets.items():
                    p[name] = (
                        model(raw.to(next(model.parameters()).device))
                        .flatten()[indices]
                        .sigmoid()
                        .cpu()
                        .numpy()
                    )
        yield row, truth, f, p


def predictions(data, controls):
    for row, y, f, p in data:
        p["intensity"] = f[:, 0]
        for name in ("texture_lr", "texture_trees"):
            model, cols = controls[name]
            p[name] = model.predict_proba(f[:, :cols])[:, 1]
        yield row, y, p


def threshold(blocks):
    keys = list(blocks[0][2])
    source = [r["volume"] for r, _, _ in blocks]
    per_source = {v: source.count(v) for v in set(source)}
    y = np.concatenate([y for _, y, _ in blocks])
    weights = np.concatenate(
        [
            np.full(len(y), 1 / (len(y) * per_source[row["volume"]]))
            for row, y, _ in blocks
        ]
    )
    cuts = {}
    for name in keys:
        p = np.concatenate([p[name] for _, _, p in blocks])
        _, recall, thresh = precision_recall_curve(y, p, sample_weight=weights)
        cuts[name] = float(thresh[np.flatnonzero(recall[:-1] >= 0.5)[-1]])
    return cuts


def stats(blocks, cuts):
    y = np.concatenate([y for _, y, _ in blocks])
    crop_weight = np.concatenate([np.full(len(y), 1 / len(y)) for _, y, _ in blocks])
    result = {
        "crops": len(blocks),
        "positive": int(y.sum()),
        "negative": int((~y).sum()),
    }
    measures = {}
    for name, cut in cuts.items():
        values = np.concatenate([p[name] for _, _, p in blocks])
        measures[name] = {
            "ap": float(average_precision_score(y, values))
            if y.any() and not y.all()
            else None,
            "crop_balanced_ap": float(
                average_precision_score(y, values, sample_weight=crop_weight)
            )
            if y.any() and not y.all()
            else None,
            "recall": float((values[y] >= cut).mean()) if y.any() else None,
            "fpr": float((values[~y] >= cut).mean()) if not y.all() else None,
        }
    result["models"] = measures
    return result


def paired_intervals(blocks, draws=1000):
    """Resample whole crops within each winding and keep every pairing intact."""
    groups = {}
    for i, (row, _, _) in enumerate(blocks):
        groups.setdefault(row["segment"], []).append(i)
    rng = np.random.default_rng(731)
    names = tuple(blocks[0][2])
    deltas = {name: [] for name in names if name != "mixed"}
    for _ in range(draws):
        sample_ids = np.concatenate([rng.choice(ids, len(ids)) for ids in groups.values()])
        chosen = [blocks[i] for i in sample_ids]
        y = np.concatenate([y for _, y, _ in chosen])
        if not y.any() or y.all():
            continue
        w = np.concatenate([np.full(len(y), 1 / len(y)) for _, y, _ in chosen])
        ap = {
            name: average_precision_score(
                y, np.concatenate([p[name] for _, _, p in chosen]), sample_weight=w
            )
            for name in names
        }
        for name in deltas:
            deltas[name].append(ap["mixed"] - ap[name])
    return {
        "draws_requested": draws,
        "intervals": {
            name: {
                "draws_with_both_classes": len(delta),
                "percentiles_2_5_and_97_5": np.percentile(delta, [2.5, 97.5]).tolist()
                if delta else None,
            }
            for name, delta in deltas.items()
        },
    }


def test_rows(manifest):
    rows = load(manifest)
    previous = set()
    files, digests = set(), set()
    for row in rows:
        if (
            row["volume"] != VOLUME
            or row["split"] != "external"
            or row["segment"] not in SEGMENTS
            or row["bag_layout"] != "center-first"
        ):
            raise ValueError("this evaluation accepts only the withheld object")
        p = manifest.parent / (row["segment"] + ".json")
        if (
            sha256(p.read_bytes()).hexdigest() != row["registration_sha256"]
            or json.loads(p.read_text())["passed"] is not True
        ):
            raise ValueError("unverified target registration")
        if (
            Path(row["file"]).name != row["file"]
            or row["file"] in files
            or row["sha256"] in digests
        ):
            raise ValueError("unsafe or repeated target crop")
        origin = tuple(row["origin_zyx"])
        if len(origin) != 3 or any(
            type(x) != int or x < 0 or x + 96 > n
            for x, n in zip(origin, (9269, 3808, 3808))
        ):
            raise ValueError("external crop out of bounds")
        if any(max(abs(a - b) for a, b in zip(origin, p)) < 192 for p in previous):
            raise ValueError("overlapping target regions")
        previous.add(origin)
        files.add(row["file"])
        digests.add(row["sha256"])
    if len(set(r["segment"] for r in rows)) < 2:
        raise ValueError("need two verified target regions")
    if not all(sum(r[k] for r in rows) > 0 for k in ("positives", "blanks")):
        raise ValueError("external set lacks a comparison class")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("mixed", "checkpoint", "paris_checkpoint", "external", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    rows = load(a.mixed)
    validate(rows)
    if len({r["volume"] for r in rows}) != 2 or any(
        r["volume"] == VOLUME for r in rows
    ):
        raise ValueError("expected two approved training sources")
    nets = {}
    for name, path in (("mixed", a.checkpoint), ("paris_only", a.paris_checkpoint)):
        weights = torch.load(path, weights_only=True, map_location="cpu")
        if (
            name == "mixed"
            and weights["manifest_sha256"] != sha256(a.mixed.read_bytes()).hexdigest()
        ):
            raise ValueError("checkpoint and training inputs differ")
        net = InkNet()
        net.load_state_dict(weights["model"])
        nets[name] = net.to(a.device).eval()
    samples = list(records(a.mixed, [r for r in rows if r["split"] == "train"]))
    controls = fit(
        np.concatenate([r[2] for r in samples]), np.concatenate([r[1] for r in samples])
    )
    val = list(
        predictions(
            records(a.mixed, [r for r in rows if r["split"] == "val"], nets), controls
        )
    )
    cuts = threshold(val)
    a.out.mkdir(exist_ok=False)
    (a.out / "frozen.json").write_text(
        json.dumps(
            {
                "cuts": cuts,
                "mixed_manifest": sha256(a.mixed.read_bytes()).hexdigest(),
                "mixed_checkpoint": sha256(a.checkpoint.read_bytes()).hexdigest(),
                "paris_checkpoint": sha256(a.paris_checkpoint.read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    test = list(predictions(records(a.external, test_rows(a.external), nets), controls))
    report = {
        "external_manifest": sha256(a.external.read_bytes()).hexdigest(),
        "external": stats(test, cuts),
        "mixed_minus_control_crop_balanced_ap": paired_intervals(test),
        "segments": {
            s: stats([x for x in test if x[0]["segment"] == s], cuts)
            for s in sorted({x[0]["segment"] for x in test})
        },
    }
    (a.out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
