"""Render all frozen w023 crops with aligned model and review-mask panels."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw
import torch

from ink_cross_scroll import SlabNet, forward, rows
from ink_reflect_train import candidate_factory
from surface_ablation import features


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tiles", "candidate", "incumbent", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    f = json.loads((a.candidate / "frozen.json").read_text())
    checkpoint = a.candidate / "reflect.pt"
    if sha256(checkpoint.read_bytes()).hexdigest() != f["checkpoint_sha256"]:
        raise ValueError("candidate digest mismatch")
    net = candidate_factory(f)(1).eval()
    net.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
    old = json.loads((a.incumbent / "frozen.json").read_text())
    for name in ("center_cnn.pt", "texture.joblib"):
        if sha256((a.incumbent / name).read_bytes()).hexdigest() != old["hashes"][name]:
            raise ValueError("comparator digest mismatch")
    cnn = SlabNet(1).eval()
    cnn.load_state_dict(torch.load(a.incumbent / "center_cnn.pt", weights_only=True)["model"])
    texture = joblib.load(a.incumbent / "texture.joblib")
    tiles = rows(a.tiles, ("pherc1667-w023",))
    board = Image.new("RGB", (1310, 60 + 286 * len(tiles)), "#f4f0e5")
    draw = ImageDraw.Draw(board)
    ranges = []
    for i, title in enumerate(("CT center", "Context model", "Previous CNN", "Texture", "Reviewed labels")):
        draw.text((12 + i * 260, 12), title, fill="#153d40", font_size=18)
    for row, (raw, known, ink, m) in enumerate(tiles):
        field = features(np.repeat(raw[4:5], 9, axis=0))[0]
        maps = [raw[4] / 255, forward(net, raw, False), forward(cnn, raw, False),
                texture.predict_proba(field.reshape(-1, field.shape[-1]))[:, 1].reshape(known.shape),
                np.where(known, ink.astype(float), .5)]
        ranges.append(dict(x=m["x"], y=m["y"], context_range=[float(maps[1].min()), float(maps[1].max())],
                           previous_range=[float(maps[2].min()), float(maps[2].max())]))
        y = 48 + row * 286
        for col, value in enumerate(maps):
            view = Image.fromarray(np.rint(255 * np.clip(value, 0, 1)).astype("u1")).resize((256, 256))
            board.paste(view.convert("RGB"), (10 + col * 260, y))
        draw.text((12, y + 259), f"w023  x={m['x']} y={m['y']}  | fixed 0–1 scale; label gray = unreviewed", fill="#153d40", font_size=16)
    board.save(a.out)
    a.out.with_suffix(".json").write_text(json.dumps(ranges, indent=2) + "\n")


if __name__ == "__main__":
    main()
