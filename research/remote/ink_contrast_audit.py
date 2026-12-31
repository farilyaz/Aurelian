"""Diagnose contrast sensitivity with frozen weights on previously scored crops."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from ink_cross_scroll import PHERC1667_TEST, forward, rows
from ink_reflect_train import candidate_factory
from ink_multisource import summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "target", "candidate", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    f = json.loads((a.candidate / "frozen.json").read_text())
    checkpoint = a.candidate / "reflect.pt"
    if sha256(checkpoint.read_bytes()).hexdigest() != f["checkpoint_sha256"]:
        raise ValueError("candidate digest mismatch")
    model = candidate_factory(f)(1).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
    torch.set_num_threads(2)
    crops = rows(a.target, PHERC1667_TEST)
    pilot_digests = {}
    for path in sorted(a.pilot.glob("tile-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            raw, known, label = (data[k] for k in ("raw", "known", "label"))
            if raw.shape != (9, 128, 128) or known.shape != (128, 128) or label.shape != known.shape:
                raise ValueError("unexpected pilot shape")
            if not np.allclose(forward(model, raw, False), data["context"], atol=1e-7, rtol=0):
                raise ValueError("pilot prediction does not reproduce")
        crops.append((raw, known, label, dict(segment="pherc0841-pilot", file=path.name)))
        pilot_digests[path.name] = sha256(path.read_bytes()).hexdigest()
    groups = defaultdict(list)
    tile_results = []
    for i, (raw, known, label, meta) in enumerate(crops):
        pred = forward(model, raw, False)
        rng = np.random.default_rng(7411+i)
        shuffled = raw.reshape(9, -1)[:, rng.permutation(128**2)].reshape(raw.shape)
        arms = dict(context=pred, score_complement=1-pred,
                    inverted_ct=forward(model, 255-raw, False),
                    shuffled_ct=forward(model, shuffled, False),
                    intensity=raw[4]/255, inverse_intensity=1-raw[4]/255,
                    uniform=np.full(known.shape, .5))
        score = (label[known], {k:v[known] for k,v in arms.items()})
        groups[meta["segment"]].append(score)
        tile_results.append(dict(metadata=meta, result=summarize([score])))
    result = {name: summarize(group) for name,group in groups.items()}
    record = dict(checkpoint_sha256=f["checkpoint_sha256"], pilot_file_hashes=pilot_digests,
        seed=7411, per_group=result, per_tile=tile_results,
        interpretation="post-hoc diagnostic on examined data; complements and polarity choices were not selected independently")
    with a.output.open("x") as out:
        out.write(json.dumps(record, indent=2)+"\n")
    print("CONTRAST_AUDIT_DONE", {k:v["metrics"] for k,v in result.items()}, flush=True)


if __name__ == "__main__":
    main()
