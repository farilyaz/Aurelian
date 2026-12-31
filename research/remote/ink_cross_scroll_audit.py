"""Audit the frozen center-plane arm without changing training, thresholds, or crops."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score

from ink_cross_scroll import PHERC1667_TEST, SlabNet, forward, rows
from ink_multisource import summarize
from surface_ablation import features, scores

REPEAT = ("pherc1667-w029", "pherc1667-w031")


def score(crops, model, matched, public):
    group = defaultdict(list)
    for raw, keep, truth, meta in crops:
        base = features(np.repeat(raw[4:5], 9, axis=0))[0]
        texture = matched.predict_proba(base.reshape(-1, base.shape[-1]))[:, 1].reshape(keep.shape)
        pred = dict(center_cnn=forward(model, raw, False), matched_texture=texture,
                    released_texture=scores(raw, public)["texture"], intensity=raw[4] / 255)
        group[meta["segment"]].append((truth[keep], {k: p[keep] for k, p in pred.items()}))
    return group


def bootstrap(groups, n=250):
    rng = np.random.default_rng(451)
    deltas = {k: [] for k in ("matched_texture", "released_texture", "intensity")}
    for _ in range(n):
        differences = defaultdict(list)
        for c in groups.values():
            sample = [c[i] for i in rng.integers(0, len(c), size=len(c))]
            label = np.concatenate([i[0] for i in sample])
            if not label.any() or label.all():
                continue
            weights = np.concatenate([np.full(len(i[0]), 1 / len(i[0])) for i in sample])
            value = {key: average_precision_score(label, np.concatenate([i[1][key] for i in sample]), sample_weight=weights)
                     for key in ("center_cnn", *deltas)}
            for key in deltas:
                differences[key].append(value["center_cnn"] - value[key])
        for key in deltas:
            if len(differences[key]) == len(groups):
                deltas[key].append(np.mean(differences[key]))
    return {k: dict(draws=len(v), interval=np.percentile(v, [2.5, 97.5]).tolist() if len(v) else None)
            for k, v in deltas.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("native", "primary", "models", "output"):
        p.add_argument(field, type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    frozen = json.loads((a.models / "frozen.json").read_text())
    for candidate in ("center_cnn.pt", "texture.joblib"):
        if sha256((a.models / candidate).read_bytes()).hexdigest() != frozen["hashes"][candidate]:
            raise ValueError("the fitted model was changed")
    public_file = a.native / "models.joblib"
    public_hash = sha256(public_file.read_bytes()).hexdigest()
    if public_hash != (a.native / "models.sha256").read_text().split()[0]:
        raise ValueError("released control digest differs")
    model = SlabNet(1).eval()
    model.load_state_dict(torch.load(a.models / "center_cnn.pt", weights_only=True)["model"])
    matched = joblib.load(a.models / "texture.joblib")
    public = joblib.load(public_file)
    primary = score(rows(a.primary, PHERC1667_TEST), model, matched, public)
    repeat_rows = rows(a.native, REPEAT)
    repeat = score(repeat_rows, model, matched, public)
    result = dict(new={k: summarize(v) for k, v in primary.items()}, repeated={k: summarize(v) for k, v in repeat.items()},
                  repeated_crops=[r[3] for r in repeat_rows], new_paired_interval=bootstrap(primary), repeated_paired_interval=bootstrap(repeat))
    with a.output.open("x") as out:
        out.write(json.dumps(result, indent=2) + "\n")
    print("AUDIT_DONE", result["new_paired_interval"], result["repeated_paired_interval"], flush=True)


if __name__ == "__main__":
    main()
