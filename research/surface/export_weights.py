"""Refit deterministically from the frozen remote tiles and verify the saved metrics."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score

from surface_ablation import fit, render, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    expected = json.loads((args.stage / "result.json").read_text())
    rows = {}
    for file in sorted(args.stage.glob("*.npz")):
        with np.load(file, allow_pickle=False) as obj:
            raw, known, label, metadata = [obj[k] for k in ("raw", "known", "label", "metadata")]
        meta = json.loads(str(metadata))
        if sha256(raw.tobytes()).hexdigest() != meta["raw_sha256"]:
            raise ValueError("staged slab digest differs")
        rows[meta["segment"], meta["y"], meta["x"]] = (raw, known, label, meta)
    def take(split):
        return [rows[r["segment"], r["y"], r["x"]] for r in expected["manifest"][split]]
    models = fit(take("train"))
    repro = defaultdict(list)
    for raw, known, truth, meta in take("validation") + take("test"):
        pred = scores(raw, models)
        repro[meta["segment"]].append((truth[known], pred["depth"][known]))
    for name, group in repro.items():
        truth = np.concatenate([y for y, _ in group]); p = np.concatenate([p for _, p in group])
        weights = np.concatenate([np.full(len(y), 1 / len(y)) for y, _ in group])
        value = average_precision_score(truth, p, sample_weight=weights)
        np.testing.assert_allclose(value, expected["results"][name]["scores"]["depth"]["crop_balanced_ap"], rtol=1e-9)
    dst = args.stage / "models.joblib"
    joblib.dump(models, dst, compress=3)
    (args.stage / "models.sha256").write_text(f"{sha256(dst.read_bytes()).hexdigest()}  models.joblib\n")
    representatives = {}
    for row in take("test"):
        _, known, label, meta = row
        key = meta["segment"]
        occupancy = int((known & label).sum())
        if key not in representatives or occupancy > representatives[key][0]:
            representatives[key] = (occupancy, row)
    panels = [(*row, scores(row[0], models)) for _, row in representatives.values()]
    render(panels, args.stage / "label-examples.png")
    (args.stage / "label-examples.json").write_text(json.dumps([
        dict(meta, reviewed_ink=count) for count, (_, _, _, meta) in representatives.values()
    ], indent=2) + "\n")
    print("All saved depth scores reproduced")


if __name__ == "__main__":
    main()
