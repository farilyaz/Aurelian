"""Post-score visualizer. Labels enter only after predictions have been saved."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, "upstream")
from tools.switchbench_kit import load_benchmark
from tools.switchbench_kit.leaderboard import load_strata


def build(mode):
    b = load_benchmark("upstream/results/switchbench_natural_v1_events.json", "patches")
    kinds = load_strata(
        "upstream/results/switchbench_natural_v1_leaderboard/strata_sf.json"
    )
    r = json.load(open(mode + "_score.json"))
    alarms = json.load(open(mode + "_alarms.json"))
    folds = json.load(open("folds.json"))
    data = []
    cached = None
    for e in r["events"]:
        if not e["counted"]:
            continue
        p = e["patch"]
        if p != cached:
            x = b.geometry[p]
            valid = np.isfinite(x).all(-1)
            field = np.zeros(valid.shape)
            field[valid] = np.load("pred/" + p + ".npz")[mode]
            field = gaussian_filter(field, 1.15) / np.maximum(
                0.05, gaussian_filter(valid.astype(float), 1.15)
            )
            cached = p
        event = next(z for z in b.events[p] if z.index == e["event_index"])
        a, c = np.unravel_index(
            np.nanargmin(np.linalg.norm(x - event.centre, axis=2)), valid.shape
        )
        crop = np.s_[max(a - 13, 0) : a + 14, max(c - 13, 0) : c + 14]
        local = x[crop] - event.centre
        k = valid[crop]
        # Local frame by least squares. Preserve 3D distances with an orthonormal basis.
        rc = np.indices(k.shape).transpose(1, 2, 0)[k]
        u, v = np.linalg.lstsq(
            rc - rc.mean(0), local[k] - local[k].mean(0), rcond=None
        )[0]
        normal = np.cross(u, v)
        normal /= max(np.linalg.norm(normal), 1e-10)
        u /= max(np.linalg.norm(u), 1e-10)
        basis = np.stack([u, np.cross(normal, u), normal]).T
        xyz = np.nan_to_num(local @ basis).round().astype(int)
        Q = np.column_stack(
            [
                xyz.reshape(-1, 3),
                np.where(k, field[crop] * 100, -1).round().astype(int).ravel(),
            ]
        )

        def project(points):
            return (
                ((np.asarray(points).reshape(-1, 3) - event.centre) @ basis)
                .round(2)
                .tolist()
            )

        key = (p, ",".join(f"{v:.1f}" for v in e["xyz"]))
        pts = np.asarray(alarms[p]).reshape(-1, 3)
        data.append(
            dict(
                id=e["event_index"],
                patch=p,
                rc=[int(a), int(c)],
                kind=kinds.get(key, "other"),
                hit=e["hit"],
                new=folds[p] == [],
                near=e["nearest_alarm_mm"],
                w=k.shape[1],
                h=k.shape[0],
                grid=Q.ravel().tolist(),
                truth=project(event.points),
                alarms=project(pts[np.linalg.norm(pts - event.centre, axis=1) < 320]),
            )
        )
    assert len(data) == 213
    obj = dict(
        events=data,
        model=mode,
        threshold=json.load(open("frozen.json"))[mode],
        metrics=json.load(open("summary.json"))[mode],
    )
    raw = Path("demo.template.html").read_text()
    Path("explorer.html").write_text(
        raw.replace("/*DATA*/", json.dumps(obj, allow_nan=False, separators=(",", ":")))
    )


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "forest")
