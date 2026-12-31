"""Fit multiscale texture controls on the existing frozen training cohort."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import ExtraTreesClassifier

from ink_cross_scroll import NATIVE_TRAIN, PARIS_TRAIN, PHERC1667_TEST, VALIDATION, rows
from ink_multisource import summarize
from surface_ablation import features


def fields(raw, invariant):
    mid = raw[4].astype(np.float32)
    mid = (mid - np.median(mid)) / max(float(np.percentile(mid, 90)-np.percentile(mid, 10)), 1)
    parts = [] if invariant else [mid]
    for sigma in (1.3, 3, 6, 12):
        smooth = gaussian_filter(mid, sigma)
        variance = np.maximum(gaussian_filter(mid*mid, sigma)-smooth*smooth, 0)
        gradient = np.hypot(gaussian_filter(mid, sigma, order=(1, 0)),
                            gaussian_filter(mid, sigma, order=(0, 1)))
        residual = mid-smooth
        parts.extend((np.abs(residual) if invariant else residual, np.sqrt(variance), gradient))
        if not invariant:
            parts.append(smooth)
    return np.stack(parts, axis=-1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "paris", "target", "pilot", "incumbent", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    training = rows(a.native, NATIVE_TRAIN) + rows(a.paris, PARIS_TRAIN)
    validation = rows(a.native, VALIDATION)
    prior = json.loads((a.incumbent / "frozen.json").read_text())
    signature = lambda m: (m["segment"], m["y"], m["x"], m["raw_sha256"])
    if {signature(r[-1]) for r in training} != {signature(r) for r in prior["train"]}:
        raise ValueError("training cohort differs from original comparator")
    texture_path = a.incumbent / "texture.joblib"
    if sha256(texture_path.read_bytes()).hexdigest() != prior["hashes"]["texture.joblib"]:
        raise ValueError("incumbent model digest differs")
    models = {"original_texture": joblib.load(texture_path)}
    a.out.mkdir(exist_ok=False)
    sample_sites = []
    rng = np.random.default_rng(211)
    for _, known, _, _ in training:
        sites = np.flatnonzero(known)
        sample_sites.append(rng.choice(sites, min(1400, len(sites)), replace=False))
    for key, invariant in (("signed_multiscale", False), ("invariant_multiscale", True)):
        xx, yy = [], []
        for (raw, known, ink, _), sites in zip(training, sample_sites):
            field = fields(raw, invariant)
            xx.append(field.reshape(-1, field.shape[-1])[sites])
            yy.append(ink.ravel()[sites])
        model = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=10, class_weight="balanced", random_state=211, n_jobs=2)
        model.fit(np.concatenate(xx), np.concatenate(yy))
        models[key] = model
        print("MULTISCALE_FITTED", key, model.n_features_in_, flush=True)
    model_file = a.out / "models.joblib"
    joblib.dump(models, model_file, compress=3)
    frozen = dict(train=[r[-1] for r in training], validation=[r[-1] for r in validation],
                  seed=211, scales=[1.3, 3, 6, 12], model_sha256=sha256(model_file.read_bytes()).hexdigest())
    (a.out / "frozen.json").write_text(json.dumps(frozen, indent=2)+"\n")

    def predict(raw):
        original = features(np.repeat(raw[4:5], 9, axis=0))[0]
        feature = {"original_texture": original, "signed_multiscale": fields(raw, False),
                   "invariant_multiscale": fields(raw, True)}
        return {key: model.predict_proba(feature[key].reshape(-1, feature[key].shape[-1]))[:, 1].reshape(raw.shape[1:])
                for key, model in models.items()}

    val_groups = defaultdict(list)
    for raw, known, ink, m in validation:
        pred = predict(raw)
        val_groups[m["segment"]].append((ink[known], {k:v[known] for k,v in pred.items()}))
    val = {k:summarize(v) for k,v in val_groups.items()}
    (a.out / "validation.json").write_text(json.dumps(val, indent=2)+"\n")
    # Target results are examined only after the models and validation record exist.
    tested = rows(a.target, PHERC1667_TEST) + rows(a.native, ("pherc1667-w029", "pherc1667-w031"))
    pilot_hashes = {}
    for path in sorted(a.pilot.glob("tile-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            tested.append((data["raw"], data["known"], data["label"], dict(segment="pherc0841-pilot", file=path.name)))
        pilot_hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    groups, tiles = defaultdict(list), []
    max_error = 0.0
    for raw, known, ink, m in tested:
        pred = predict(raw)
        max_error = max(max_error, float(np.max(np.abs(fields(raw, True)-fields(255-raw, True)))))
        score = (ink[known], {k:v[known] for k,v in pred.items()})
        groups[m["segment"]].append(score)
        tiles.append(dict(metadata=m, result=summarize([score])))
    if max_error > 1e-4:
        raise ValueError("contrast-invariant features failed parity")
    result = dict(per_winding={k:summarize(v) for k,v in groups.items()}, per_tile=tiles,
                  pilot_hashes=pilot_hashes, invariant_max_feature_error=max_error,
                  limitation="exploratory controls designed after examining the target regions")
    (a.out / "result.json").write_text(json.dumps(result, indent=2)+"\n")
    print("MULTISCALE_COMPLETE", {k:v["metrics"] for k,v in result["per_winding"].items()}, flush=True)


if __name__ == "__main__":
    main()
