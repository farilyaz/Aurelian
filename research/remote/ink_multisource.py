"""Compare a depth-order-invariant, source-balanced surface ink model on unopened splits."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from surface_ablation import HttpReader, crops, scores

TRAIN_NATIVE = {"w035", "w039", "w040"}
TRAIN_TRANSFER = {"pherc1667-w029", "pherc1667-w031"}
EXTERNAL = ("phercparis4-w02", "phercparis4-w03", "phercparis4-w05")
SEED = 8501


def invariant(raw):
    x = raw.astype(np.float32)
    x = (x - np.median(x)) / max(float(np.percentile(x, 90) - np.percentile(x, 10)), 1)
    mid = x[4]
    fields = [mid]
    for radius in (1.3, 3.0):
        smoothed = gaussian_filter(x, (0, radius, radius))
        local = smoothed[4]
        fields.extend((local, mid - local, np.sqrt(np.maximum(gaussian_filter(mid * mid, radius) - local * local, 0))))
        for k in (1, 2, 3, 4):
            near, far = x[4 - k], x[4 + k]
            a, b = smoothed[4 - k], smoothed[4 + k]
            fields.extend(((near + far) * 0.5 - mid, np.abs(near - far), (a + b) * 0.5 - local, np.abs(a - b)))
    return np.stack(fields, axis=-1)


def staged(directory):
    rows = defaultdict(list)
    for f in sorted(directory.glob("*.npz")):
        with np.load(f, allow_pickle=False) as p:
            raw, known, label = [p[k] for k in ("raw", "known", "label")]
            m = json.loads(str(p["metadata"]))
        name = m["segment"]
        if name not in TRAIN_NATIVE | TRAIN_TRANSFER | {"pherc0814-46527"}:
            continue
        if sha256(raw.tobytes()).hexdigest() != m["raw_sha256"]:
            raise ValueError(f"staged slab hash differs: {f.name}")
        rows[name].append((raw, known, label, m))
    return rows


def fit(rows, sources):
    rng = np.random.default_rng(SEED)
    features, labels, weights = [], [], []
    for names in sources:
        samples = [r for name in sorted(names) for r in rows[name]]
        if any(not rows[name] for name in names):
            raise ValueError("training winding is missing")
        source_truth = np.concatenate([label[known] for _, known, label, _ in samples])
        if not source_truth.any() or source_truth.all():
            raise ValueError("training acquisition lacks both classes")
        xx, yy = [], []
        for raw, known, label, _ in samples:
            site = np.flatnonzero(known)
            at = rng.choice(site, min(1500, len(site)), replace=False)
            field = invariant(raw)
            xx.append(field.reshape(-1, field.shape[-1])[at])
            yy.append(label.ravel()[at])
        y = np.concatenate(yy)
        features.append(np.concatenate(xx))
        labels.append(y)
        weights.append(np.where(y, .5 / max(1, y.sum()), .5 / max(1, (~y).sum())))
    model = ExtraTreesClassifier(n_estimators=80, min_samples_leaf=12, random_state=SEED, n_jobs=2)
    all_weights = np.concatenate(weights)
    return model.fit(np.concatenate(features), np.concatenate(labels), sample_weight=all_weights / all_weights.mean())


def predict(raw, incumbent, one, mixed):
    old = scores(raw, incumbent)
    field = invariant(raw)
    grid = field.reshape(-1, field.shape[-1])
    return {"intensity": old["intensity"], "center_texture": old["texture"], "ordered_depth": old["depth"],
            "averaged_direction": (old["depth"] + old["reversed"]) / 2,
            "invariant_native": one.predict_proba(grid)[:, 1].reshape(raw.shape[1:]),
            "invariant_multisource": mixed.predict_proba(grid)[:, 1].reshape(raw.shape[1:])}


def summarize(group):
    y = np.concatenate([item[0] for item in group])
    counts = dict(ink=int(y.sum()), blank=int((~y).sum()), crops=len(group))
    if not y.any() or y.all():
        return counts | dict(metrics={})
    weight = np.concatenate([np.full(len(item[0]), 1 / len(item[0])) for item in group])
    result = {}
    for k in group[0][1]:
        p = np.concatenate([pred[k] for _, pred in group])
        result[k] = dict(ap=average_precision_score(y, p), balanced_ap=average_precision_score(y, p, sample_weight=weight), auc=roc_auc_score(y, p))
    return counts | dict(metrics=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    known = staged(a.stage)
    old_file = a.stage / "models.joblib"
    old_hash = sha256(old_file.read_bytes()).hexdigest()
    if old_hash != (a.stage / "models.sha256").read_text().split()[0]:
        raise ValueError("incumbent surface model digest differs")
    incumbent = joblib.load(old_file)
    one = fit(known, [TRAIN_NATIVE])
    mixed = fit(known, [TRAIN_NATIVE, TRAIN_TRANSFER])
    model_file = a.out / "models.joblib"
    joblib.dump((one, mixed), model_file, compress=3)
    freeze = dict(incumbent_sha256=old_hash, candidate_sha256=sha256(model_file.read_bytes()).hexdigest(),
                  training={name: [item[-1] for item in known[name]] for name in sorted(TRAIN_NATIVE | TRAIN_TRANSFER)},
                  external=list(EXTERNAL), seed=SEED)
    (a.out / "frozen.json").write_text(json.dumps(freeze, indent=2) + "\n")
    print("FROZEN", {k: len(v) for k, v in freeze["training"].items()}, flush=True)
    rd = HttpReader(2 * 2**30)
    report, manifest = {}, {}
    for name in (*EXTERNAL, "pherc0814-46527"):
        test = list(crops(rd, name, "external", 5, [])) if name in EXTERNAL else known[name]
        if not test:
            print(f"No usable test tiles: {name}", flush=True)
            continue
        group = []
        for raw, mask, truth, _ in test:
            pred = predict(raw, incumbent, one, mixed)
            group.append((truth[mask], {k: v[mask] for k, v in pred.items()}))
        report[name] = summarize(group)
        manifest[name] = [r[-1] for r in test]
        (a.out / "result.json").write_text(json.dumps(dict(results=report, manifest=manifest, staged_bytes=rd.used), indent=2) + "\n")
        print(name, report[name], flush=True)
    print("EXPERIMENT_DONE", flush=True)


if __name__ == "__main__":
    main()
