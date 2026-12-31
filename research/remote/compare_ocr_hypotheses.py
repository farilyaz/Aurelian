"""Compare supported optical hypotheses by image position on an identical crop."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def letters(obj):
    return [mark | {"line": line["line"]} for line in obj["lines"] for mark in line["letters"] if mark["kept"]]


def intersection(a, b):
    y, z, x, w = a["box"]
    yy, zz, xx, ww = b["box"]
    common = max(0, min(z, zz) - max(y, yy)) * max(0, min(w, ww) - max(x, xx))
    union = (z - y) * (w - x) + (zz - yy) * (ww - xx) - common
    return common / union if union > 0 else 0


def compare(public, candidate):
    if public["input_shape"] != candidate["input_shape"] or public["weights"]["sha256"] != candidate["weights"]["sha256"]:
        raise ValueError("the maps were not read in the same coordinates with the same optical weights")
    src, dest = letters(public), letters(candidate)
    matches = []
    if src and dest:
        overlaps = np.array([[intersection(a, b) for b in dest] for a in src])
        i, j = linear_sum_assignment(-(overlaps >= .25).astype(float) - .01 * overlaps)
        for a, b in zip(i, j):
            if overlaps[a, b] >= .25:
                matches.append(dict(reference=src[a], candidate=dest[b], iou=float(overlaps[a, b]), same_glyph=src[a]["glyph"] == dest[b]["glyph"]))
    return dict(reference_status=public["control"]["status"], candidate_status=candidate["control"]["status"],
                reference_count=len(src), candidate_count=len(dest), spatial_pairs=len(matches),
                same_glyph=sum(m["same_glyph"] for m in matches), pairs=matches)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidates", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    ref = json.loads(args.reference.read_text())
    report = {path.stem: compare(ref, json.loads(path.read_text())) for path in args.candidates}
    with args.output.open("x") as f:
        f.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
