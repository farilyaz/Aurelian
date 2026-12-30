"""Separate the two failure modes of a sheet-switch detector.

For every confirmed event, report the maximum detector score within the 1.0 mm
match radius of the event, split by whether the saved alarms hit it. A missed
event with a high local score is a *peak-selection* failure (the model saw it
but no alarm landed). A missed event with a low local score is a *model* failure
(the features did not respond). The split decides where to spend effort next.

The saved per-event scores live in `diagnostic.json` (produced by the full
pipeline: v0 fits and v1 predictions). If `pred/` is present this script
recomputes them from scratch and checks they match the saved file; otherwise it
verifies the saved file against the headline counts and prints the summary.

Usage: python switchbench/diagnose.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def saved_rows():
    doc = json.loads((ROOT / "diagnostic.json").read_text())
    return doc["events"]


def recompute():
    sys.path.insert(0, str(ROOT / "upstream"))
    from scipy.spatial import cKDTree
    from tools.switchbench_kit import load_benchmark, load_alarms, score

    b1 = load_benchmark(
        ROOT / "upstream/results/switchbench_natural_v1_events.json", ROOT / "patches"
    )
    r_vx = 1.0 * b1.mm
    res = score(b1, load_alarms(ROOT / "ct_alarms.json", b1, detector="ct"), bootstrap=0)
    hit = {e["event_index"]: e["hit"] for e in res["events"]}
    rows = []
    for p in b1.patches:
        s = np.load(ROOT / f"pred/{p}.npz")["ct"]
        valid = np.isfinite(b1.geometry[p]).all(-1)
        pts = b1.geometry[p][valid]
        sfull = np.zeros(valid.shape)
        sfull[valid] = s
        tree = cKDTree(pts)
        for e in b1.events[p]:
            if e.status != "confirmed":
                continue
            ids = tree.query_ball_point(e.points, r_vx)
            ids = np.concatenate(ids) if len(ids) else np.array([], dtype=int)
            maxsc = float(sfull[valid][ids].max()) if len(ids) else -1.0
            rows.append(
                {
                    "event_index": int(e.index),
                    "patch": p,
                    "hit": bool(hit[e.index]),
                    "local_max_score": round(maxsc, 6),
                }
            )
    return sorted(rows, key=lambda r: r["event_index"])


def report(rows):
    hits = np.array([r["local_max_score"] for r in rows if r["hit"]])
    miss = np.array([r["local_max_score"] for r in rows if not r["hit"]])
    print(f"hit:  n={len(hits)} mean={hits.mean():.3f} median={np.median(hits):.3f} "
          f"min={hits.min():.3f} max={hits.max():.3f}")
    print(f"miss: n={len(miss)} mean={miss.mean():.3f} median={np.median(miss):.3f} "
          f"min={miss.min():.3f} max={miss.max():.3f}")
    for c in (0.7, 0.5, 0.3):
        print(f"missed events with local score >= {c}: {(miss >= c).sum()}/{len(miss)}")
    return len(hits), len(miss), int((miss >= 0.7).sum())


def main():
    rows = saved_rows()
    counts = report(rows)
    assert counts == (47, 247, 31), counts
    if (ROOT / "pred").is_dir():
        fresh = recompute()
        assert fresh == rows, "saved diagnostic.json disagrees with recomputed scores"
        print("recomputed from pred/ and matched diagnostic.json exactly")


if __name__ == "__main__":
    main()
