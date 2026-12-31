"""Evaluate identical labeled centers under both training methods. No threshold tuning on test."""

from pathlib import Path
import json, hashlib, argparse
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from train_ink import validate, sample, InkNet


def metrics(y, s):
    if len(np.unique(y)) != 2:
        raise ValueError("need both classes in each evaluated segment")
    p, r, th = precision_recall_curve(y, s)
    best = np.flatnonzero(r >= 0.5)[-1]
    cut = th[best]
    return dict(
        prevalence=float(np.mean(y)),
        fpr_at_50_recall=float(np.mean(s[y == 0] >= cut)),
        recall_at_cut=float(r[best]),
        validation_candidate_cut=float(cut),
        ap=float(average_precision_score(y, s)),
        precision_at_50_recall=float(p[np.flatnonzero(r >= 0.5)[-1]]),
        blank_mean=float(s[y == 0].mean()),
        n=int(len(y)),
        ink=int(y.sum()),
    )


@torch.inference_mode()
def compare(manifest, center, slab, split="val", dev="cpu", freeze=None):
    rows = list(map(json.loads, manifest.read_text().splitlines()))
    validate(rows)
    mixed = len({r["volume"] for r in rows}) > 1
    variant = "rotate" if any(r["volume"] == "20260411134726" for r in rows) else "slab"
    files = [
        manifest,
        center,
        slab,
        center.parent / "run.json",
        slab.parent / "run.json",
    ] + [
        Path(__file__).with_name(f)
        for f in ("compare.py", "ink.py", "train_ink.py", "rotations.py", "paris.py")
    ]
    identity = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    if split == "test":
        if freeze is None:
            raise ValueError("test needs a frozen validation choice")
        locked = json.loads(freeze.read_text())
        if locked.get("identity") != identity or locked.get("split") != "val":
            raise ValueError("changed evaluation inputs")
    elif split != "val":
        raise ValueError("split")
    nets = {}
    steps = {}
    for mode, checkpoint in [("center", center), (variant, slab)]:
        d = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if (
            d["mode"] != mode
            or d["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest()
        ):
            raise ValueError("incompatible checkpoint")
        net = InkNet()
        net.load_state_dict(d["model"])
        nets[mode] = net.to(dev).eval()
        steps[mode] = d["step"]
    runs = [
        json.loads((file.parent / "run.json").read_text()) for file in (center, slab)
    ]
    if runs[0]["completed"] != runs[1]["completed"] or any(
        r["completed"] != r["requested"] for r in runs
    ):
        raise ValueError("unequal or interrupted trials")
    groups = {}
    for row in rows:
        if row["split"] != split:
            continue
        if row.get("bag_layout") != "center-first":
            raise ValueError("unknown center")
        x, p, n = sample(manifest.parent, row, dev)
        c = p[:, 0].unique()
        if (c < 0).any() or torch.isin(c, n).any():
            raise ValueError("invalid centers")
        idx = torch.cat([c, n])
        y = (torch.arange(len(idx)) < len(c)).long().numpy()
        intensity = x.flatten()[idx].float().cpu().numpy() / 255
        values = [
            net(x).flatten()[idx].sigmoid().cpu().numpy() for net in nets.values()
        ]
        group = row["volume"] if mixed else row["segment"]
        groups.setdefault(group, []).append(np.stack([y, intensity, *values]))
    if not groups:
        raise ValueError("no rows for split")
    result = {
        "identity": identity,
        "completed": runs[0]["completed"],
        "split": split,
        "steps": steps,
        "segments": {},
    }
    for seg, blocks in groups.items():
        y, gray, a, b = np.concatenate(blocks, axis=1)
        weights = np.concatenate([np.full(q.shape[1], 1 / q.shape[1]) for q in blocks])
        segment = {}
        for k, values in [("intensity", gray), ("center", a), (variant, b)]:
            stats = metrics(y, values)
            stats["crop_balanced_ap"] = float(
                average_precision_score(y, values, sample_weight=weights)
            )
            if split == "test":
                # Threshold is frozen on validation. Do not report a threshold fitted to test.
                for field in [
                    "precision_at_50_recall",
                    "recall_at_cut",
                    "fpr_at_50_recall",
                    "validation_candidate_cut",
                ]:
                    del stats[field]
                cut = locked["cuts"][k]
                stats.update(
                    frozen_cut=cut,
                    recall=float((values[y == 1] >= cut).mean()),
                    false_positive_rate=float((values[y == 0] >= cut).mean()),
                )
            segment[k] = stats
        result["segments"][seg] = segment
    if split == "val" and freeze is not None:
        if mixed:
            matrices = [np.concatenate(x, axis=1) for x in groups.values()]
            merged = np.concatenate(matrices, axis=1)
            # Every scroll contributes the same total validation weight.
            balanced = np.concatenate(
                [np.full(m.shape[1], 1.0 / m.shape[1]) for m in matrices]
            )
            result["cuts"] = {}
            for key, pred in zip(("intensity", "center", variant), merged[1:]):
                _, recall, thresholds = precision_recall_curve(
                    merged[0], pred, sample_weight=balanced
                )
                result["cuts"][key] = float(
                    thresholds[np.flatnonzero(recall >= 0.5)[-1]]
                )
            result["selected"] = max(
                ("center", variant),
                key=lambda key: np.mean(
                    [s[key]["crop_balanced_ap"] for s in result["segments"].values()]
                ),
            )
        else:
            if len(groups) != 1:
                raise ValueError("freeze requires one validation segment")
            result["cuts"] = {
                k: v["validation_candidate_cut"] for k, v in segment.items()
            }
            result["selected"] = max(
                ("center", variant), key=lambda k: segment[k]["crop_balanced_ap"]
            )
        with freeze.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    elif split == "test":
        result["selected"] = locked["selected"]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("manifest", "center", "slab"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--split", choices=["val", "test"], default="val")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--freeze", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    print(
        json.dumps(
            compare(
                args.manifest,
                args.center,
                args.slab,
                args.split,
                args.device,
                args.freeze,
            ),
            indent=2,
        )
    )
