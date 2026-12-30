"""Filter and render real saved SwitchBench events to PNG."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def redraw(event, out, yaw, pitch):
    raw = np.asarray(event["grid"]).reshape(event["h"], event["w"], 4)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    view = np.array([[cy, sy * sp], [0, cp], [-sy, cy * sp]])
    path = raw[:, :, :3] @ view
    valid = raw[:, :, 3] >= 0
    lo, hi = path[valid].min(0), path[valid].max(0)
    scale = min(660 / max(hi[0] - lo[0], 1), 465 / max(hi[1] - lo[1], 1))

    def screen(p):
        return (p - (lo + hi) / 2) * scale + [370, 319]

    img = Image.new("RGB", (740, 620), "#12252c")
    d = ImageDraw.Draw(img)
    d.text((20, 16), "Aurelian | SwitchBench event replay", fill="#eeece2", font_size=23)
    d.text((20, 48), f"{event['patch']} • event {event['id']} • {event['kind']} • {'hit' if event['hit'] else 'miss'}", fill="#eeece2", font_size=15)
    for a in (0, 1):
        points = screen(path.swapaxes(0, a))
        keep = valid.swapaxes(0, a)
        weight = raw[:, :, 3].swapaxes(0, a)
        for u, v, p in zip(points[:-1][keep[:-1] & keep[1:]], points[1:][keep[:-1] & keep[1:]], weight[:-1][keep[:-1] & keep[1:]]):
            d.line((tuple(u), tuple(v)), fill=(45 + int(p), 110, 123), width=2)
    for key, color, radius in (("truth", "#ffd46c", 4), ("alarms", "#ff7487", 5)):
        for x, y in screen(np.asarray(event[key]).reshape(-1, 3) @ view):
            if 10 <= x <= 730 and 72 <= y <= 560:
                d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    d.text((20, 586), "Yellow: labeled switch   Rose: detector alarm   Local crop shown in an orthographic view", fill="#eeece2")
    img.save(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=("gradual", "abrupt", "other"))
    p.add_argument("--outcome", choices=("hit", "miss"))
    p.add_argument("--new", action="store_true")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--yaw", type=float, default=23)
    p.add_argument("--pitch", type=float, default=30)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    with gzip.open(Path(__file__).with_name("events.json.gz"), "rt") as f:
        events = json.load(f)["events"]
    subset = [e for e in events if (a.kind is None or a.kind == e["kind"])
              and (a.outcome is None or (a.outcome == "hit") == e["hit"])
              and (not a.new or e["new"])]
    if a.out is None:
        for i, e in enumerate(subset):
            print(i, e["patch"], e["id"], e["kind"], "hit" if e["hit"] else "miss")
    elif not 0 <= a.index < len(subset):
        p.error("index is outside the selected event list")
    else:
        redraw(subset[a.index], a.out, np.radians(a.yaw), np.radians(a.pitch))


if __name__ == "__main__":
    main()
