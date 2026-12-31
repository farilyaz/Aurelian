"""Test frozen center-plane detection against matched spatial and depth controls."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import joblib

from ink_cross_scroll import PHERC1667_TEST, SlabNet, forward, rows
from ink_multisource import summarize
from surface_ablation import features


def block_shuffle(raw, rng):
    blocks = raw.reshape(9, 8, 16, 8, 16).transpose(1, 3, 0, 2, 4)
    mixed = blocks.reshape(64, 9, 16, 16)[rng.permutation(64)]
    return mixed.reshape(8, 8, 9, 16, 16).transpose(2, 0, 3, 1, 4).reshape(raw.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiles", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frozen = json.loads((args.models / "frozen.json").read_text())
    checkpoint = args.models / "center_cnn.pt"
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    if digest != frozen["hashes"]["center_cnn.pt"]:
        raise ValueError("checkpoint differs from freeze")
    if any(r["segment"].startswith("pherc1667") for r in frozen["train"] + frozen["validation"]):
        raise ValueError("test scroll appeared before model freeze")
    torch.set_num_threads(2)
    model = SlabNet(1).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
    texture_file = args.models / "texture.joblib"
    if sha256(texture_file.read_bytes()).hexdigest() != frozen["hashes"]["texture.joblib"]:
        raise ValueError("texture comparator differs from freeze")
    texture = joblib.load(texture_file)
    groups = defaultdict(list)
    cores = defaultdict(list)
    manifest = []
    for raw, keep, truth, meta in rows(args.tiles, PHERC1667_TEST):
        seed = int(sha256(meta["raw_sha256"].encode()).hexdigest()[:8], 16)
        arms = {"center": forward(model, raw, False)}
        field = features(np.repeat(raw[4:5], 9, axis=0))[0]
        arms["matched_texture"] = texture.predict_proba(field.reshape(-1, field.shape[-1]))[:, 1].reshape(keep.shape)
        for offset in (-4, -2, 2, 4):
            shifted = raw.copy()
            shifted[4] = raw[4 + offset]
            arms[f"depth_{offset:+d}"] = forward(model, shifted, False)
        arms["block_shuffle_16"] = forward(model, block_shuffle(raw, np.random.default_rng(seed)), False)
        shuffled = raw.reshape(9, -1)[:, np.random.default_rng(seed).permutation(128**2)].reshape(raw.shape)
        arms["pixel_shuffle"] = forward(model, shuffled, False)
        uniform = np.full_like(raw, np.median(raw[4]))
        arms["constant"] = forward(model, uniform, False)
        arms["uniform_score"] = np.full(keep.shape, .5)
        groups[meta["segment"]].append((truth[keep], {k: v[keep] for k, v in arms.items()}))
        core = keep.copy()
        core[:8] = core[-8:] = False
        core[:, :8] = core[:, -8:] = False
        if core.any():
            cores[meta["segment"]].append((truth[core], {k: v[core] for k, v in arms.items()}))
        manifest.append(meta)
    result = {k: summarize(v) for k, v in groups.items()}
    metrics = [v["metrics"] for v in result.values() if v["metrics"]]
    macro = {k: float(np.mean([m[k]["balanced_ap"] for m in metrics])) for k in metrics[0]}
    record = dict(checkpoint_sha256=digest, texture_sha256=frozen["hashes"]["texture.joblib"],
                  seed_policy="first 32 bits of sha256(raw_sha256 UTF-8)",
                  block_pixels=16, depth_plane_index_stride=4, reviewed_grid_um=9.596,
                  per_winding=result, macro_balanced_ap=macro, core_border=8,
                  core_per_winding={k: summarize(v) for k, v in cores.items()}, tiles=manifest)
    with args.output.open("x") as out:
        out.write(json.dumps(record, indent=2) + "\n")
    print("SIGNAL_CONTROLS_COMPLETE", macro, flush=True)


if __name__ == "__main__":
    main()
