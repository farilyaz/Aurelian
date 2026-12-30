"""Fit the production detectors on all of SwitchBench-natural v0 and save them.

This is the same Extra Trees model as the benchmark, but fitted on every v0
patch at once (no group holdout) so it can be shipped and applied to a new
mesh by `predict.py`. It is a reference model trained on PHercParis4; treat
its alarms on other scrolls as review candidates, not ground truth.

Run after `bash run.sh fetch` and `bash run.sh geometry` in a working checkout
that has the patches, cache and profiles.
"""
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, "upstream")
from sklearn.ensemble import ExtraTreesClassifier

from detector import features, training
from tools.switchbench_kit import load_benchmark

here = Path(__file__).resolve().parent


def main():
    b0 = load_benchmark(here / "upstream/results/switchbench_natural_v0_events.json",
                        here / "patches")
    for mode in ("geo", "ct"):
        Xs, Ys = [], []
        for p in b0.patches:
            y = training(b0.geometry[p], b0.events[p], b0.negatives[p])
            f = features(b0.geometry[p])[0]
            if mode == "ct":
                from ct_features import profile_cues
                c = profile_cues(b0.geometry[p], np.load(here / f"profiles/{p}.npz")["ct"])
                f = np.column_stack([f, c])
            Xs.append(f[y >= 0])
            Ys.append(y[y >= 0])
        X, Y = np.concatenate(Xs), np.concatenate(Ys)
        rng = np.random.default_rng(113)
        sel = (Y == 1) | (rng.random(len(Y)) < 15000 / len(Y))
        clf = ExtraTreesClassifier(n_estimators=80, min_samples_leaf=6, max_features="sqrt",
                                   class_weight="balanced", n_jobs=-1, random_state=42)
        clf.fit(X[sel], Y[sel])
        out = here / f"model_{mode}.joblib"
        joblib.dump(clf, out, compress=3)
        print(mode, "samples", X.shape, "positive", int((Y == 1).sum()), "->", out)


if __name__ == "__main__":
    main()
