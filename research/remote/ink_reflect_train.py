"""Train a reflected-context model with the existing source and split policy."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ink_cross_scroll import NATIVE_TRAIN, PARIS_TRAIN, PHERC1667_TEST, VALIDATION, SlabNet, forward, rows, train_cnn
from ink_multisource import summarize
from ink_padding_ablation import reflected
from surface_ablation import features


class ReflectNet(SlabNet):
    def forward(self, x):
        return super().forward(F.pad(x, (7, 7, 7, 7), mode="reflect"))[:, 7:-7, 7:-7]


class ContextNet(nn.Module):
    receptive_radius = 31

    def __init__(self, channels):
        super().__init__()
        layers = []
        previous = channels
        for dilation, width in ((1, 16), (2, 16), (4, 16), (8, 16), (16, 8)):
            layers.extend((nn.Conv2d(previous, width, 3, padding=dilation, dilation=dilation), nn.SiLU()))
            previous = width
        layers.append(nn.Conv2d(previous, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        padded = F.pad(x, (32, 32, 32, 32), mode="reflect")
        return self.net(padded)[:, 0, 32:-32, 32:-32]


def candidate_factory(record):
    kind = record.get("model_kind", "reflect")
    if kind not in ("reflect", "context"):
        raise ValueError("unknown frozen architecture")
    return ContextNet if kind == "context" else ReflectNet


def freeze(a):
    native, paris = rows(a.native, NATIVE_TRAIN), rows(a.paris, PARIS_TRAIN)
    validation = rows(a.native, VALIDATION)
    a.out.mkdir(exist_ok=False)
    path = a.out / "reflect.pt"
    factory = ContextNet if a.context else ReflectNet
    logs = train_cnn([native, paris], validation, a.depth, path, model_factory=factory, steps=a.steps)
    record = dict(train=[r[-1] for r in native + paris], validation=[r[-1] for r in validation],
                  logs=logs, steps=a.steps, seed=6119, depth=a.depth,
                  checkpoint_sha256=sha256(path.read_bytes()).hexdigest(),
                  reflection_halo=32 if a.context else 7, model_kind="context" if a.context else "reflect",
                  parameters=sum(p.numel() for p in factory(9 if a.depth else 1).parameters()),
                  architecture="reflected context during training and inference")
    (a.out / "frozen.json").write_text(json.dumps(record, indent=2) + "\n")
    print("REFLECT_MODEL_FROZEN", flush=True)


def evaluate(a):
    frozen = json.loads((a.out / "frozen.json").read_text())
    if any(r["segment"].startswith("pherc1667") for r in frozen["train"] + frozen["validation"]):
        raise ValueError("test scroll entered fit or selection")
    path = a.out / "reflect.pt"
    if sha256(path.read_bytes()).hexdigest() != frozen["checkpoint_sha256"]:
        raise ValueError("checkpoint changed")
    depth = frozen.get("depth", False)
    candidate = candidate_factory(frozen)(9 if depth else 1).eval()
    candidate.load_state_dict(torch.load(path, weights_only=True)["model"])
    old = json.loads((a.incumbent / "frozen.json").read_text())
    for name in ("center_cnn.pt", "texture.joblib"):
        if sha256((a.incumbent / name).read_bytes()).hexdigest() != old["hashes"][name]:
            raise ValueError("incumbent changed")
    incumbent = SlabNet(1).eval()
    incumbent.load_state_dict(torch.load(a.incumbent / "center_cnn.pt", weights_only=True)["model"])
    texture = joblib.load(a.incumbent / "texture.joblib")
    groups = defaultdict(list)
    tile_metrics = []
    manifest = []
    crops = rows(a.target, PHERC1667_TEST) + rows(a.native, ("pherc1667-w029", "pherc1667-w031"))
    for raw, keep, truth, meta in crops:
        field = features(np.repeat(raw[4:5], 9, axis=0))[0]
        uniform = np.full_like(raw, np.median(raw[4]))
        pred = dict(candidate=forward(candidate, raw, depth), original=forward(incumbent, raw, False),
                    corrected_original=reflected(incumbent, raw),
                    texture=texture.predict_proba(field.reshape(-1, field.shape[-1]))[:, 1].reshape(keep.shape),
                    candidate_constant=forward(candidate, uniform, depth))
        groups[meta["segment"]].append((truth[keep], {k: v[keep] for k, v in pred.items()}))
        tile_metrics.append(dict(segment=meta["segment"], x=meta["x"], y=meta["y"],
            **summarize([(truth[keep], {k: v[keep] for k, v in pred.items()})])))
        manifest.append(meta)
    result = {k: summarize(v) for k, v in groups.items()}
    macro = {}
    for cohort, names in (("primary", PHERC1667_TEST), ("repeat", ("pherc1667-w029", "pherc1667-w031"))):
        metrics = [result[n]["metrics"] for n in names]
        macro[cohort] = {k: float(np.mean([m[k]["balanced_ap"] for m in metrics])) for k in metrics[0]}
    informative = [r for r in tile_metrics if r["metrics"]]
    within_crop = {key: float(np.mean([r["metrics"][key]["ap"] for r in informative]))
                   for key in informative[0]["metrics"]} if informative else {}
    (a.out / "result.json").write_text(json.dumps(dict(per_winding=result, macro=macro, tiles=manifest,
        per_tile=tile_metrics, within_crop_ap=within_crop, two_class_crops=len(informative),
        checkpoint_sha256=frozen["checkpoint_sha256"], incumbent_hashes=old["hashes"]), indent=2) + "\n")
    print("REFLECT_EVAL_COMPLETE", macro, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "evaluate"))
    p.add_argument("--context", action="store_true", help="train the 63-pixel receptive-field candidate")
    p.add_argument("--steps", type=int, choices=range(80, 3201, 80), default=640)
    p.add_argument("--depth", action="store_true", help="use the nine-plane slab with reversal augmentation and inference averaging")
    for name in ("native", "paris", "target", "incumbent", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    (freeze if a.action == "freeze" else evaluate)(a)
