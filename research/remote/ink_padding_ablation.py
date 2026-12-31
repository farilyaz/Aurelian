"""Evaluate reflected context with the frozen center CNN on matched pixels."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.nn import functional as F

from ink_cross_scroll import PHERC1667_TEST, SlabNet, forward, image, rows
from ink_multisource import summarize
from surface_ablation import features


@torch.inference_mode()
def reflected(model, raw):
    # Normalize the original image before adding context. A seven-pixel halo
    # exceeds the six-pixel receptive-field radius of this frozen architecture.
    x = F.pad(image(raw, False), (7, 7, 7, 7), mode="reflect")
    return model(x)[0, 7:-7, 7:-7].sigmoid().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiles", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    frozen = json.loads((args.models / "frozen.json").read_text())
    for name in ("center_cnn.pt", "texture.joblib"):
        if sha256((args.models / name).read_bytes()).hexdigest() != frozen["hashes"][name]:
            raise ValueError("fitted model digest differs")
    model = SlabNet(1).eval()
    model.load_state_dict(torch.load(args.models / "center_cnn.pt", weights_only=True)["model"])
    texture = joblib.load(args.models / "texture.joblib")
    torch.set_num_threads(2)
    groups = defaultdict(list)
    largest_core_error = 0.0
    constant_spread = []
    manifest = []
    cohort = ("pherc1667-w029", "pherc1667-w031") if args.repeat else PHERC1667_TEST
    for raw, keep, truth, meta in rows(args.tiles, cohort):
        a, b = forward(model, raw, False), reflected(model, raw)
        largest_core_error = max(largest_core_error, float(np.max(np.abs(a[8:-8, 8:-8] - b[8:-8, 8:-8]))))
        uniform = np.full_like(raw, np.median(raw[4]))
        constant = reflected(model, uniform)
        constant_spread.append(float(np.ptp(constant)))
        field = features(np.repeat(raw[4:5], 9, axis=0))[0]
        pred = dict(original=a, reflected=b, reflected_constant=constant,
                    texture=texture.predict_proba(field.reshape(-1, field.shape[-1]))[:, 1].reshape(keep.shape))
        groups[meta["segment"]].append((truth[keep], {k: v[keep] for k, v in pred.items()}))
        manifest.append(meta)
    if largest_core_error > 1e-5 or max(constant_spread) > 1e-5:
        raise ValueError("reflected context changed the valid interior or created constant-input structure")
    report = {k: summarize(v) for k, v in groups.items()}
    metrics = [r["metrics"] for r in report.values() if r["metrics"]]
    macro = {k: float(np.mean([r[k]["balanced_ap"] for r in metrics])) for k in metrics[0]}
    record = dict(per_winding=report, macro_balanced_ap=macro, max_core_error=largest_core_error,
                  max_constant_spread=max(constant_spread), halo=7, hashes=frozen["hashes"], tiles=manifest)
    with args.output.open("x") as out:
        out.write(json.dumps(record, indent=2) + "\n")
    print("PADDING_ABLATION_COMPLETE", macro, largest_core_error, max(constant_spread), flush=True)


if __name__ == "__main__":
    main()
