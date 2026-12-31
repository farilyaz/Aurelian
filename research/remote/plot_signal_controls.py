"""Render the saved whole-crop and interior control results."""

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
    arms = ["center", "matched_texture", "depth_-2", "block_shuffle_16", "pixel_shuffle", "constant", "uniform_score"]
    labels = ["Aurelian center", "Matched texture", "Earlier plane (−8 indices)", "16 px block shuffle", "Pixel shuffle", "Constant CT", "Uniform score"]
    full = [j["macro_balanced_ap"][k] for k in arms]
    core = [np.mean([r["metrics"][k]["balanced_ap"] for r in j["core_per_winding"].values()]) for k in arms]
    fig, ax = plt.subplots(figsize=(9, 5.3))
    pos = np.arange(len(arms))
    ax.barh(pos - .18, full, height=.34, color="#879da8", label="Whole crop")
    ax.barh(pos + .18, core, height=.34, color="#12685e", label="Interior, 8 px border excluded")
    ax.set_yticks(pos, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, .32)
    ax.set_xlabel("Mean crop-balanced average precision across four PHerc1667 windings")
    ax.set_title("Frozen model audit on 24 real crops")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(a.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
