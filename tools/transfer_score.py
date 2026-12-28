"""Produce complete aggregate PHerc0139 tables. Require all attempted windows."""

from pathlib import Path
import numpy as np
import csv
from geometry_check import triangles, distance
from robustness import run


def main():
    folder = Path("ph139")
    files = [folder / f"w{i:02d}.npz" for i in range(12)]
    if not all(f.exists() for f in files):
        raise SystemExit("Incomplete PHerc0139 transfer")
    rows = []
    for i, path in enumerate(files):
        d = np.load(path)
        x, s = d["X"], abs(d["S"])
        k = np.isfinite(s)
        ref = np.load(folder / f"inputs/{i}.npz")["X"].astype(float)
        dt = distance(x[k].astype(float), triangles(ref)) if k.any() else np.empty(0)
        n = int(np.isfinite(x).all(-1).sum())
        rows.append(
            [
                i,
                int(d["original_cells"]),
                float(d["angle"]),
                n,
                n < 50,
                k.sum(),
                (s < 3).sum(),
                (s > 8).sum(),
                (dt < 3).sum(),
                (dt > 8).sum(),
                (s > 8).sum() < 100,
            ]
        )
    with open("transfer.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "id original_cells angle final_cells failed scored near far triangle_near triangle_far low_evidence".split()
        )
        w.writerows(rows)
    run("ph139")
    data = np.array([a[3:] for a in rows], int).sum(0)
    with open("ph139_offsets.csv") as f:
        offset = np.array(
            [row[3:] for row in list(csv.reader(f))[1:] if row[1:3] == ["0", "0"]], int
        ).sum(0)
    print("cells failed scored near far triangle_near triangle_far low_evidence", data)
    print("votes near far lost removed conservative_lost conservative_removed", offset)


if __name__ == "__main__":
    main()
