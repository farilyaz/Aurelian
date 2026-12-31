"""Fit the original texture baseline on the expanded CNN training cohort."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np

from ink_cross_scroll import NATIVE_TRAIN, PARIS_TRAIN, PHERC1667_TEST, rows
from ink_multisource import summarize
from surface_ablation import features, fit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "paris", "target", "cnn", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    training = rows(a.native, NATIVE_TRAIN) + rows(a.paris, PARIS_TRAIN)
    frozen = json.loads((a.cnn / "frozen.json").read_text())
    signature = lambda m: (m["segment"], m["y"], m["x"], m["raw_sha256"])
    if {signature(r[-1]) for r in training} != {signature(m) for m in frozen["train"]}:
        raise ValueError("texture and CNN training cohorts differ")
    a.out.mkdir(exist_ok=False)
    model, _ = fit([(np.repeat(raw[4:5], 9, axis=0), known, ink, meta)
                   for raw, known, ink, meta in training])
    path = a.out / "texture.joblib"
    joblib.dump(model, path, compress=3)
    groups = defaultdict(list)
    tested = rows(a.target, PHERC1667_TEST) + rows(a.native, ("pherc1667-w029", "pherc1667-w031"))
    for raw, known, ink, meta in tested:
        field = features(np.repeat(raw[4:5], 9, axis=0))[0]
        pred = model.predict_proba(field[known])[:, 1]
        groups[meta["segment"]].append((ink[known], {"texture": pred}))
    result = {k: summarize(v) for k, v in groups.items()}
    report = dict(train=[r[-1] for r in training], tested=[r[-1] for r in tested],
                  model_sha256=sha256(path.read_bytes()).hexdigest(), per_winding=result)
    (a.out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print("EXPANDED_TEXTURE_DONE", {k:v["metrics"]["texture"]["balanced_ap"] for k,v in result.items()}, flush=True)


if __name__ == "__main__":
    main()
