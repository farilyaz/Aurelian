"""Calibrate a surface ensemble on old scans and freeze it before a new windings test."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from ink_multisource import summarize
from surface_ablation import HttpReader, crops, scores

CALIBRATION = ({"w041"}, {"pherc1667-w029", "pherc1667-w031"})
EXTERNAL = ("phercparis4-w06", "phercparis4-w07", "phercparis4-w09")
TERMS = ("intensity", "center_texture", "depth_consensus")


def features(raw, model):
    p = scores(raw, model)
    depth = (p["depth"] + p["reversed"]) / 2
    fields = (p["intensity"], p["texture"], depth)
    ranked = np.stack([rankdata(x).reshape(x.shape) / x.size for x in fields], axis=-1)
    return ranked, dict(intensity=p["intensity"], center_texture=p["texture"], ordered_depth=p["depth"], depth_consensus=depth)


def crop_ap(truth, score):
    y = np.concatenate(truth)
    if not y.any() or y.all():
        raise ValueError("calibration needs both classes")
    weight = np.concatenate([np.full(len(a), 1 / len(a)) for a in truth])
    return float(average_precision_score(y, np.concatenate(score), sample_weight=weight))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    path = a.stage / "models.joblib"
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != (a.stage / "models.sha256").read_text().split()[0]:
        raise ValueError("public models digest mismatch")
    model = joblib.load(path)
    data = [[], []]
    for f in sorted(a.stage.glob("*.npz")):
        with np.load(f, allow_pickle=False) as item:
            m = json.loads(str(item["metadata"]))
            for i, allowed in enumerate(CALIBRATION):
                if m["segment"] in allowed:
                    raw, known, y = [item[k] for k in ("raw", "known", "label")]
                    if sha256(raw.tobytes()).hexdigest() != m["raw_sha256"]:
                        raise ValueError("calibration CT digest differs")
                    x, _ = features(raw, model)
                    data[i].append((x[known], y[known], m))
    candidates = [np.array(x) / 4 for x in product(range(5), repeat=len(TERMS)) if sum(x) == 4]
    def score_candidate(w):
        v = [crop_ap([y for _, y, _ in rows], [x @ w for x, _, _ in rows]) for rows in data]
        return min(v), float(np.mean(v)), -float(np.sum((w - 1 / 3) ** 2))

    coeff = max(candidates, key=score_candidate)
    frozen = dict(terms=dict(zip(TERMS, coeff.tolist())), min_and_mean_calibration_ap=score_candidate(coeff)[:2],
                  incumbent_sha256=digest, calibration=[[m for _, _, m in rows] for rows in data], external=list(EXTERNAL))
    (a.out / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print("FROZEN", frozen["terms"], flush=True)
    results, manifest = {}, {}
    rd = HttpReader(2 * 2**30)
    for name in EXTERNAL:
        groups, tiles = [], []
        for raw, mask, truth, m in crops(rd, name, "external", 5, []):
            ranked, controls = features(raw, model)
            controls["equal_rank_blend"] = ranked.mean(axis=-1)
            controls["calibrated_rank_blend"] = ranked @ coeff
            groups.append((truth[mask], {k: v[mask] for k, v in controls.items()}))
            tiles.append(m)
        if groups:
            results[name] = summarize(groups)
            manifest[name] = tiles
        else:
            results[name] = {"crops": 0, "metrics": {}}
        (a.out / "result.json").write_text(json.dumps(dict(results=results, manifest=manifest, bytes=rd.used), indent=2) + "\n")
        print(name, results[name], flush=True)
    print("EXPERIMENT_DONE", flush=True)


if __name__ == "__main__":
    main()
