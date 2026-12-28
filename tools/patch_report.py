"""Check the restart outside the tangent neighborhood on both grids."""

from pathlib import Path
import numpy as np
from rescue import score
from geometry_check import triangles, distance


def check(name):
    data = np.load(f"patch_trials/{name}.npz")
    if name == "g0":
        seed = np.load("seed_replay/input0.npz")
        ref, r, c = seed["ref"], int(seed["y"]), int(seed["w"])
    else:
        ref, r, c = np.load("ph139/inputs/10.npz")["X"], 35, 35
    ref = ref.astype(float)
    x = data["X"].astype(float)
    valid = np.isfinite(x).all(-1)
    assert x.shape == (160, 190, 3)
    if valid.sum() >= 50:
        s, ij = score(x, valid, ref, r, c)
        s[77:84, 92:99] = np.nan
        np.testing.assert_allclose(data["S"], s, equal_nan=True)
        s[(abs(ij - [r, c]) < 4).all(-1)] = np.nan
    else:
        s = np.full(valid.shape, np.nan)
    k = np.isfinite(s)
    dt = distance(x[k], triangles(ref)) if k.any() else np.empty(0)
    return [
        int(data["initial"]),
        valid.sum(),
        k.sum(),
        (abs(s) < 3).sum(),
        (abs(s) > 8).sum(),
        (dt < 3).sum(),
        (dt > 8).sum(),
    ]


if __name__ == "__main__":
    lines = [
        "# Restarting from a known patch",
        "",
        "These two sites were selected because both the original center and rotation attempts stalled. The restart uses up to 25 known points at roughly 20 voxel spacing, checked against M7. It uses the original round limits of 100 and 80 respectively. The baseline results remain unchanged.",
        "",
        "| Site | Supported start | Final | Scored | Near | Far | Triangle near | Triangle far |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("g0", "w031"):
        counts = check(name)
        lines.append(
            f"| [{name}](patch_trials/{name}.npz) | "
            + " | ".join(f"{v:,}" for v in counts)
            + " |"
        )
    lines += [
        "",
        "The final count includes supplied points. Scoring excludes the central 7×7 trace cells and matches within four grid steps of the seed on both reference axes. Saved S arrays have the first exclusion only. Near means under 3 voxels and far means over 8. Both distance methods use the same reference, which also supplied the starting geometry. This measures extension from a known patch. It cannot establish physical sheet identity or independent recovery from one point.",
    ]
    Path("patch_report.md").write_text("\n".join(lines) + "\n")
    print(*lines[6:8], sep="\n")
