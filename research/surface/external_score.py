"""Evaluate the already-fitted surface weights on two independent Paris4 windings."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from surface_ablation import HttpReader, crops, render, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    digest = sha256(args.model.read_bytes()).hexdigest()
    if digest != (args.model.parent / "models.sha256").read_text().split()[0]:
        raise ValueError("frozen model checksum differs")
    models = joblib.load(args.model)
    args.out.mkdir(exist_ok=False)
    rd = HttpReader(2 * 2**30)
    report, panels = {}, []
    for name in ("phercparis4-w00", "phercparis4-w01"):
        crops_kept = []
        for raw, known, label, meta in crops(rd, name, "external", 5, []):
            pred = scores(raw, models)
            crops_kept.append((raw, known, label, meta, pred))
        if not crops_kept:
            raise ValueError("no reviewed external tiles")
        t = np.concatenate([label[known] for _, known, label, _, _ in crops_kept])
        if not t.any() or t.all():
            raise ValueError("an external winding lacks both classes")
        w = np.concatenate([np.full(int(known.sum()), 1 / known.sum()) for _, known, _, _, _ in crops_kept])
        summary = {}
        for k in crops_kept[0][-1]:
            s = np.concatenate([pred[k][known] for _, known, _, _, pred in crops_kept])
            summary[k] = dict(ap=average_precision_score(t, s), crop_balanced_ap=average_precision_score(t, s, sample_weight=w), auc=roc_auc_score(t, s))
        report[name] = dict(scores=summary, ink=int(t.sum()), blank=int((~t).sum()), crops=[meta for _, _, _, meta, _ in crops_kept])
        panels.append(max(crops_kept, key=lambda row: int((row[1] & row[2]).sum())))
        print(name, summary, flush=True)
    (args.out / "paris4-external.json").write_text(json.dumps(dict(weights_sha256=digest, bytes=rd.used, results=report), indent=2) + "\n")
    render(panels, args.out / "paris4-external.png")


if __name__ == "__main__":
    main()
