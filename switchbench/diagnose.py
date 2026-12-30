"""Separate the two failure modes of a sheet-switch detector.

For every confirmed event, report the maximum detector score within the 1.0 mm
match radius of the event, split by whether the saved alarms hit it. A missed
event with a high local score is a *peak-selection* failure (the model saw it
but no alarm landed). A missed event with a low local score is a *model* failure
(the features did not respond). The split decides where to spend effort next.

Usage: python switchbench/diagnose.py  (reads pred/*.npz and ct_alarms.json)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "upstream")
from scipy.spatial import cKDTree
from tools.switchbench_kit import load_benchmark, load_alarms, score


def main():
    here = Path(__file__).resolve().parent
    b1 = load_benchmark(
        here / "upstream/results/switchbench_natural_v1_events.json", here / "patches"
    )
    r_vx = 1.0 * b1.mm
    res = score(b1, load_alarms(here / "ct_alarms.json", b1, detector="ct"), bootstrap=0)
    hit = {e["event_index"]: e["hit"] for e in res["events"]}

    rows = []
    for p in b1.patches:
        s = np.load(here / f"pred/{p}.npz")["ct"]
        valid = np.isfinite(b1.geometry[p]).all(-1)
        pts = b1.geometry[p][valid]
        sfull = np.zeros(valid.shape)
        sfull[valid] = s
        tree = cKDTree(pts)
        for e in b1.events[p]:
            if e.status != "confirmed":
                continue
            ids = np.concatenate(tree.query_ball_point(e.points, r_vx))
            local = sfull[valid][ids].max() if len(ids) else -1.0
            rows.append((local, hit[e.index]))

    rows = np.asarray(rows)
    for flag, label in ((1, "hit"), (0, "miss")):
        m = rows[rows[:, 1] == flag][:, 0]
        print(f"{label}: n={len(m)} mean={m.mean():.3f} median={np.median(m):.3f} "
              f"min={m.min():.3f} max={m.max():.3f}")
    misses = rows[rows[:, 1] == 0][:, 0]
    print(f"missed events with local score >= 0.7 (frozen cut): {(misses >= 0.7).sum()}/{len(misses)}")
    print(f"missed events with local score >= 0.5: {(misses >= 0.5).sum()}/{len(misses)}")
    print(f"missed events with local score >= 0.3: {(misses >= 0.3).sum()}/{len(misses)}")


if __name__ == "__main__":
    main()
