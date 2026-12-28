"""Automatic CT follow-up. Keep geometry settings and evaluate on the same groups."""

from pathlib import Path
import numpy as np
import json
import evaluate
from ct_features import profile_cues
from tools.switchbench_kit.geometry import load_tifxyz
from tools.switchbench_kit import load_benchmark, from_xyz, score
from detector import training, alarms
from sklearn.ensemble import ExtraTreesClassifier


def matrix(p):
    with np.load(f"cache/{p}.npz") as z:
        f = z["f"]
    with np.load(f"ctcache/{p}.npz") as z:
        c = z["c"]
    return np.column_stack([f, c])


def main():
    splits = json.load(open("folds.json"))
    out = Path("ctcache")
    out.mkdir(exist_ok=True)
    for p in splits:
        dest = out / (p + ".npz")
        source = Path("profiles") / (p + ".npz")
        if dest.exists() or not source.exists():
            continue
        x = load_tifxyz(Path("patches") / p)
        c = profile_cues(x, np.load(source)["ct"])
        np.savez(dest, c=c)
    if len(list(out.glob("*.npz"))) != len(splits):
        raise SystemExit("Missing CT inputs")
    b = load_benchmark("upstream/results/switchbench_natural_v0_events.json", "patches")
    samples = {}
    for p in b.patches:
        y = training(b.geometry[p], b.events[p], b.negatives[p])
        samples[p] = (matrix(p)[y >= 0], y[y >= 0])

    def folds(p):
        return tuple(splits[p]) if isinstance(splits[p], list) else (splits[p],)

    for excluded in sorted(set(map(folds, splits))):
        X, Y = map(
            np.concatenate,
            zip(*(samples[p] for p in b.patches if splits[p] not in excluded)),
        )
        rng = np.random.default_rng(113)
        sel = (Y == 1) | (rng.random(len(Y)) < 15000 / len(Y))
        clf = ExtraTreesClassifier(
            n_estimators=80,
            min_samples_leaf=6,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=1,
            random_state=42,
        )
        clf.fit(X[sel], Y[sel])
        for p in splits:
            if folds(p) != excluded:
                continue
            file = Path(f"pred/{p}.npz")
            with np.load(file) as d:
                arr = {name: d[name] for name in ("forest", "baseline")}
            a = matrix(p)
            arr["ct"] = np.concatenate(
                [
                    clf.predict_proba(a[i : i + 40000])[:, 1]
                    for i in range(0, len(a), 40000)
                ]
            )
            temp = file.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez(f, **arr)
            temp.replace(file)
        print("fit", excluded, flush=True)
    vals = {p: np.load(f"pred/{p}.npz")["ct"] for p in b.patches}
    options = []
    for cut in np.arange(0.1, 1.01, 0.02):
        mapping = {p: alarms(b.geometry[p], vals[p], cut) for p in b.patches}
        r = score(b, from_xyz(b, mapping), bootstrap=10)
        fa = r["false_alarms"]["per_100mm"]
        if fa <= 0.36:
            options.append((r["recall"]["hits"], -fa, round(float(cut), 3)))
    cfg = json.load(open("frozen.json"))
    cfg["ct"] = max(options)[2]
    Path("frozen.json").write_text(json.dumps(cfg))
    print("CT selection", max(options), flush=True)
    evaluate.main()


if __name__ == "__main__":
    main()
