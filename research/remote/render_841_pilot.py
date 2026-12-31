"""Render the saved pilot crops with fixed prediction scales."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    files = sorted(a.pilot.glob("tile-*.npz"))
    if not files:
        raise ValueError("no accepted pilot tiles")
    board = Image.new("RGB", (1310, 50 + 286 * len(files)), "#f4f0e5")
    draw = ImageDraw.Draw(board)
    for col, title in enumerate(("CT mean 4×4", "Context CNN", "Original CNN", "Texture", "Organizer labels")):
        draw.text((12 + col*260, 10), title, fill="#153d40", font_size=17)
    for row, file in enumerate(files):
        with np.load(file, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            maps = [data["raw"][4]/255, data["context"], data["original"], data["texture"],
                    np.where(data["known"], data["label"].astype(float), .5)]
        y = 44 + row*286
        for col, values in enumerate(maps):
            view = Image.fromarray(np.rint(255*np.clip(values, 0, 1)).astype("u1")).resize((256, 256))
            board.paste(view.convert("RGB"), (10 + col*260, y))
        draw.text((12, y+258), f"PHerc0841 native y,x={meta['origin_native_yx']} | fixed 0-1 scale; label gray = excluded", fill="#153d40", font_size=16)
    board.save(a.output)


if __name__ == "__main__":
    main()
