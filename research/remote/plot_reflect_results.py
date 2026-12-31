"""Render per-winding comparisons from the frozen reflected model evaluation."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    j = json.loads(a.report.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), gridspec_kw={"width_ratios": [2, 1]})
    arms = [("candidate", "Candidate CNN", "#12685e"),
            ("original", "Previous CNN", "#879da8"), ("texture", "Texture", "#c8884c")]
    for ax, names, title in zip(axes, [("w013", "w018", "w023", "w028"), ("w029", "w031")],
                                ["Primary regions", "Repeat regions"]):
        for i, (key, label, color) in enumerate(arms):
            values = [j["per_winding"]["pherc1667-" + name]["metrics"][key]["balanced_ap"] for name in names]
            ax.bar(np.arange(len(names)) + (i - 1) * .24, values, .24, label=label, color=color)
        ax.set_xticks(np.arange(len(names)), names)
        ax.set_title(title)
        peak = max(j["per_winding"]["pherc1667-" + name]["metrics"][key]["balanced_ap"]
                   for name in names for key, _, _ in arms)
        ax.set_ylim(0, max(.06, peak * 1.1))
        ax.set_ylabel("Crop-balanced average precision")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Aurelian · frozen checkpoint on six PHerc1667 windings")
    fig.tight_layout()
    fig.savefig(a.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
