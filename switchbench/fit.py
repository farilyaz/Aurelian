"""Develop on v0 only. Hold out one of five physical groups per patch."""

from pathlib import Path
import sys, json

sys.path.insert(0, "upstream")
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from scipy.spatial import cKDTree
from tools.switchbench_kit import load_benchmark, score, from_xyz
from tools.switchbench_kit.geometry import load_tifxyz
from detector import alarms, training


def groups(bench):
    # Connect patches if any valid vertices are within one match radius.
    xyz = {p: x[np.isfinite(x).all(-1)] for p, x in bench.geometry.items()}
    boxes = {p: (x.min(0), x.max(0)) for p, x in xyz.items()}
    trees = {p: cKDTree(x) for p, x in xyz.items()}
    roots = {p: p for p in xyz}
    for p, (lo, hi) in boxes.items():
        for q, (low, high) in boxes.items():
            if q >= p or np.any(lo > high + 105) or np.any(low > hi + 105):
                continue
            if np.isfinite(trees[p].query(xyz[q], distance_upper_bound=105)[0]).any():
                a, b = roots[p], roots[q]
                roots = {i: a if g == b else g for i, g in roots.items()}
    components = sorted(
        set(roots.values()), key=lambda p: (-list(roots.values()).count(p), p)
    )
    return {p: components.index(roots[p]) % 5 for p in xyz}, boxes, trees


def fit():
    b = load_benchmark("upstream/results/switchbench_natural_v0_events.json", "patches")
    folds, boxes, trees = groups(b)
    print("v0", len(folds), np.bincount(list(folds.values())), flush=True)
    labels = {}
    for p in b.patches:
        y = training(b.geometry[p], b.events[p], b.negatives[p])
        labels[p] = (np.load(f"cache/{p}.npz")["f"][y >= 0], y[y >= 0])
    out = Path("pred")
    out.mkdir(exist_ok=True)
    mapping = {}
    for d in sorted(Path("patches").glob("*/x.tif")):
        p = d.parent.name
        if p in folds:
            mapping[p] = folds[p]
            continue
        x = load_tifxyz(d.parent)
        x = x[np.isfinite(x).all(-1)]
        neighbors = []
        for q, (lo, hi) in boxes.items():
            if np.any(x.min(0) > hi + 105) or np.any(x.max(0) < lo - 105):
                continue
            if np.isfinite(trees[q].query(x, distance_upper_bound=105)[0]).any():
                neighbors.append(folds[q])
        mapping[p] = sorted(set(neighbors))
    Path("folds.json").write_text(json.dumps(mapping, indent=1))

    def key(p):
        return tuple(mapping[p]) if isinstance(mapping[p], list) else (mapping[p],)

    for excluded in sorted(set(map(key, mapping))):
        xx, yy = map(
            np.concatenate,
            zip(*(labels[p] for p in b.patches if folds[p] not in excluded)),
        )
        rng = np.random.default_rng(113)
        sel = (yy == 1) | (rng.random(len(yy)) < 15000 / len(yy))
        clf = ExtraTreesClassifier(
            n_estimators=64,
            min_samples_leaf=6,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=1,
            random_state=42,
        )
        clf.fit(xx[sel], yy[sel])
        print("fit", excluded, sel.sum(), yy.sum(), flush=True)
        for p in mapping:
            if key(p) == excluded:
                with np.load(f"cache/{p}.npz") as d:
                    v = clf.predict_proba(d["f"])[:, 1]
                    np.savez(out / (p + ".npz"), forest=v, baseline=d["b"])
    print("done")


def tune():
    b = load_benchmark("upstream/results/switchbench_natural_v0_events.json", "patches")
    frozen = {}
    for mode in ("baseline", "forest"):
        values = {p: np.load(f"pred/{p}.npz")[mode] for p in b.patches}
        candidates = []
        for cut in np.arange(0.02, 1.01, 0.02):
            a = {p: alarms(b.geometry[p], values[p], cut) for p in b.patches}
            res = score(b, from_xyz(b, a), bootstrap=10)
            fa = res["false_alarms"]["per_100mm"]
            hits = res["recall"]["hits"]
            if fa <= 0.36:
                candidates.append((hits, -fa, round(cut, 3)))
        print(mode, sorted(candidates, reverse=True)[:4])
        frozen[mode] = max(candidates)[2]
    Path("frozen.json").write_text(json.dumps(frozen))


if __name__ == "__main__":
    fit()
    tune()
