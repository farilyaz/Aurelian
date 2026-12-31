"""Render an auditable annotated-ink detection, with no glyph or word inference."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from surface_ablation import ENTRIES, HttpReader, array, checked_read, hf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    meta = next(r for r in json.loads((a.panel / "report.json").read_text())["reports"] if r["segment"].endswith("w028"))
    with (a.panel / "w028-regions.csv").open(newline="") as source:
        candidate = next(row for row in csv.DictReader(source) if int(row["reviewed_pixels"]) == int(row["pixels"])
                         and int(row["annotated_ink_pixels"]) / int(row["pixels"]) >= .9)
    x, y, w, h = (int(candidate[k]) for k in ("x", "y", "width", "height"))
    oy, ox = meta["origin_yx"]
    y0, x0 = max(oy, y-64), max(ox, x-64)
    y1, x1 = min(oy+meta["shape"][0], y+h+64), min(ox+meta["shape"][1], x+w+64)
    e = ENTRIES[meta["segment"]]
    rd = HttpReader(64*2**20)
    raw, mask, gt = [checked_read(array(rd, location), (z, y0, x0), (z+1, y1, x1))[0]
                     for location, z in ((meta["ct_source"], 54),
                     (hf + (e["validation_mask"] or e["supervision_mask"]).removesuffix(".zarray"), 10),
                     (hf + e["inklabels"].removesuffix(".zarray"), 10))]
    sl = np.s_[y0-oy:y1-oy, x0-ox:x1-ox]
    cutoff = json.loads((a.panel / "thresholds.json").read_text())["center_cnn"]
    with np.load(a.panel / "w028-scores.npz", allow_pickle=False) as scores:
        model = scores["center_cnn"][sl].astype(np.float32)
    ink = (gt > 0) & (mask > 0)
    detected = model > cutoff
    lo, hi = np.percentile(raw, (3, 97))
    ct = np.rint(np.clip((raw.astype(float) - lo) / max(hi-lo, 1), 0, 1) * 255).astype("u1")
    color = np.repeat(ct[..., None], 3, axis=-1)
    marked = color.copy()
    marked[detected] = np.rint((0.45 * marked[detected] + 0.55 * np.array([48, 223, 217]))).astype("u1")
    label = color.copy()
    edge = ink ^ binary_erosion(ink)
    label[edge] = [246, 184, 61]
    titles = ("Central CT", "CNN above frozen threshold", "Organizer ink annotation")
    scale = 2
    tilew, tileh = (x1-x0)*scale, (y1-y0)*scale
    canvas = Image.new("RGB", (3*tilew+42, tileh+103), "#f0ece2")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 9), "Aurelian | PHerc1667 w028 detection close-up", fill="#173339", font_size=20)
    for i, a2 in enumerate((color, marked, label)):
        start = 12+i*(tilew+9)
        canvas.paste(Image.fromarray(a2).resize((tilew, tileh), Image.Resampling.NEAREST), (start, 57))
        draw.text((start, 35), titles[i], fill="#173339", font_size=15)
        draw.rectangle((start+scale*(x-x0), 57+scale*(y-y0),
                        start+scale*(x+w-x0)-1, 57+scale*(y+h-y0)-1), outline="white", width=2)
    draw.text((12, 65+tileh), f"Box x={x}, y={y}, w={w}, h={h} | {candidate['annotated_ink_pixels']}/{candidate['pixels']} component pixels annotated ink", fill="#173339", font_size=13)
    draw.text((12, 83+tileh), "Threshold overlay uses archived float16 scores. Counts use the original float32 detection ledger.", fill="#173339")
    canvas.save(a.out)
    a.out.with_suffix(".json").write_text(json.dumps(dict(component=candidate, origin_yx=[y0, x0], shape_yx=[y1-y0, x1-x0],
               threshold=cutoff, selection="first area-sorted fully reviewed w028 component with at least 90% overlap"), indent=2) + "\n")


if __name__ == "__main__":
    main()
