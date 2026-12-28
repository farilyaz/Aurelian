"""Recompute the headline metrics offline and check the reference tables."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent


def run(*args):
    subprocess.run([sys.executable, *args], cwd=HERE, check=True)


def totals(name, columns, **filters):
    with (HERE / name).open() as f:
        rows = [
            r for r in csv.DictReader(f) if all(r[k] == v for k, v in filters.items())
        ]
    return [
        sum(int({"True": "1", "False": "0"}.get(r[k], r[k])) for r in rows)
        for k in columns.split()
    ]


def main():
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    run("-m", "unittest", "test_guard", "test_patch")
    for program in ("patch_compare", "patch_report", "seed_results", "transfer_score"):
        run(program + ".py")
    assert totals("transfer.csv", "failed final_cells scored near far") == [
        1,
        36402,
        34330,
        21244,
        7327,
    ]
    assert totals(
        "ph139_offsets.csv",
        "votes near far conservative_lost conservative_removed",
        dy="0",
        dx="0",
    ) == [120, 17217, 6096, 258, 2002]
    assert totals("seeds.csv", "failed near far", seed="center") == [1, 19462, 2525]
    assert totals("seeds.csv", "failed near far", seed="mean") == [2, 13147, 4467]
    assert totals(
        "patch_compare.csv", "final scored near far", site="4", method="patch"
    ) == [5468, 5406, 3284, 541]
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "revised"
        run(
            "papyrusdrift.py",
            "stress/0306B_f0.npz",
            str(out),
            "--marks",
            "example_marks.csv",
            "--threshold",
            ".25",
        )
        coords = np.stack([tifffile.imread(out / f"{a}.tif") for a in "zyx"], axis=-1)
        k = (coords >= 0).all(-1)
        assert k.sum() == 12190
        np.testing.assert_allclose(
            coords[k], np.load(HERE / "stress/0306B_f0.npz")["X"][k]
        )
    print("All reference totals and exported coordinates verified.")


if __name__ == "__main__":
    main()
