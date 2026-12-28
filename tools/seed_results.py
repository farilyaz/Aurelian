"""Compare historical and corrected seeds without hiding failed openings."""

import csv, numpy as np
from robustness import assess
from geometry_check import triangles, distance
from pilot import trial


def run():
    rows = []
    for i in range(7):
        base = np.load(f"seed_replay/input{i}.npz")
        changed = np.load(f"seed_replay/result{i}.npz")
        y, w = int(base["y"]), int(base["w"])
        ref = base["ref"].astype(float)
        normal = np.cross(
            *[
                np.nanmean(g, axis=(0, 1))
                for g in np.gradient(ref[y - 3 : y + 4, w - 3 : w + 4], axis=(0, 1))
            ]
        )
        normal /= np.linalg.norm(normal)
        for name, x, s, seed in [
            ("mean", base["old"], abs(changed["original_S"]), base["p"]),
            ("center", changed["X"], abs(changed["S"]), ref[y, w].round(4)),
        ]:
            k = np.isfinite(x).all(-1)
            good = np.isfinite(s)
            g = x[80, 95]
            u = round(float((seed - ref[y, w]) @ normal), 2)
            v = round(float((g - seed) @ normal), 2) if k[80, 95] else ""
            dt = (
                distance(x[good].astype(float), triangles(ref))
                if good.any()
                else np.empty(0)
            )
            _, _, _, score = trial(x, s)
            rows.append(
                [
                    i,
                    name,
                    u,
                    v,
                    k.sum(),
                    int(k.sum() < 50),
                    good.sum(),
                    (s < 3).sum(),
                    (s > 8).sum(),
                    (dt < 3).sum(),
                    (dt > 8).sum(),
                    (k & (score <= 0.25)).sum(),
                    *assess(x, s, 0, 0),
                ]
            )
    with open("seeds.csv", "w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            "start seed initial_offset later_change cells failed scored near far triangle_near triangle_far retained_025 votes test_near test_far lost_010 removed_010 lost_025 removed_025".split()
        )
        writer.writerows(rows)
    for row in rows:
        print(*row)


if __name__ == "__main__":
    run()
