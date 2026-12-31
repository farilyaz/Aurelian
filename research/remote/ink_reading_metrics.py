"""Compare the detection panels at identical retrospective false-positive rates."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

from surface_ablation import HttpReader, array, checked_read


def metrics(stage):
    report = json.loads((stage / "report.json").read_text())
    rd = HttpReader(128 * 2**20, Path("papyrus-label-aliases.json"))
    out = {}
    for m in report["reports"]:
        h, w = m["shape"]
        y0, x0 = m["origin_yx"]
        keep, truth = np.zeros((h, w), bool), np.zeros((h, w), bool)
        mask, ink = (array(rd, m[k].removesuffix(".zarray")) for k in ("mask_source", "label_source"))
        for y in range(0, h, 128):
            for x in range(0, w, 128):
                box = np.s_[y:y+128, x:x+128]
                i, j = y0+y, x0+x
                try:
                    keep[box] = checked_read(mask, (10, i, j), (11, i+128, j+128))[0] > 0
                    if keep[box].any():
                        truth[box] = checked_read(ink, (10, i, j), (11, i+128, j+128))[0] > 0
                except ValueError as error:
                    if "missing chunk" not in str(error):
                        raise
                    keep[box] = False
        wname = m["segment"].split("-")[-1]
        with np.load(stage / f"{wname}-scores.npz", allow_pickle=False) as data:
            valid = keep & np.isfinite(data["center_cnn"])
            y = truth[valid]
            if y.sum() != m["reviewed_ink"] or (~y).sum() != m["reviewed_blank"]:
                raise ValueError("reviewed sites differ from the archived detection report")
            out[wname] = {}
            for key in data.files:
                s = data[key][valid].astype("f4")
                if not np.isfinite(s).all():
                    raise ValueError("model is missing a compared prediction")
                fpr, recall, _ = roc_curve(y, s)
                # At a tie the ROC interpolates between adjoining operating points.
                out[wname][key] = dict(ap=average_precision_score(y, s), recall_at_fpr_05=np.interp(.05, fpr, recall),
                                      recall_at_fpr_10=np.interp(.10, fpr, recall))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(metrics(a.stage), indent=2) + "\n")
