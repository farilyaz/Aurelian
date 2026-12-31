"""Verify a completed mixed-scroll run and prepare a private evidence report."""

import argparse
import hashlib
import json
from pathlib import Path

EXTERNAL = "18b63161b3a14403dd30d8da2a93701a7933825275e56dfa7bd0233574c62035"
TRAINING = "0d396b5d51280632e17eefd20b072cec7af5951828345d6f4873c58c275e0e64"
CONTROL = "67e7671bf3147f83ee0f35753db818908b18340db14c5e31b34d866cc26df90a"
BASELINES = ("paris_only", "intensity", "texture_lr", "texture_trees")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(directory, name):
    return json.loads((directory / name).read_text())


def report(directory):
    run = load(directory, "run.json")
    holdout = load(directory, "result.json")
    locked = load(directory, "frozen.json")
    if (
        run["mode"] != "center"
        or run["requested"] != 8544
        or sum(run["source_updates"].values()) != run["completed"]
        or set(run["source_updates"]) != {"20260411134726", "20250728140407"}
        or max(run["source_updates"].values()) - min(run["source_updates"].values()) > 1
        or locked["mixed_manifest"] != TRAINING
        or locked["paris_checkpoint"] != CONTROL
        or locked["mixed_checkpoint"] != sha(directory / "best.pt")
        or holdout["external_manifest"] != EXTERNAL
        or set(holdout["segments"]) != {"w029", "w031"}
    ):
        raise ValueError("run provenance or checkpoint digest mismatch")
    pooled = holdout["external"]
    if (pooled["crops"], pooled["positive"], pooled["negative"]) != (16, 1663, 6070):
        raise ValueError("held-out occupancy changed")
    scores = pooled["models"]
    mixed = scores["mixed"]
    comparisons = holdout["mixed_minus_control_crop_balanced_ap"]["intervals"]
    strongest = max(BASELINES, key=lambda name: scores[name]["crop_balanced_ap"])
    supported = (
        run["completed"] == run["requested"]
        and all(comparisons[k]["percentiles_2_5_and_97_5"][0] > 0 for k in BASELINES)
        and all(
            seg["models"]["mixed"]["crop_balanced_ap"]
            > max(seg["models"][k]["crop_balanced_ap"] for k in BASELINES)
            for seg in holdout["segments"].values()
        )
        and mixed["recall"] >= max(0.10, scores[strongest]["recall"] - 0.05)
        and mixed["fpr"] <= scores[strongest]["fpr"] + 0.05
    )
    names = {
        "mixed": "Two-scroll InkNet", "paris_only": "Paris4-only InkNet",
        "intensity": "Raw intensity", "texture_lr": "Texture logistic regression",
        "texture_trees": "Texture ExtraTrees",
    }
    lines = [
        "# Cross-scroll ink transfer to PHerc1667", "",
        ("The compact detector met the held-out evidence gate. This private draft is ready for research review."
         if supported else "The compact detector did not meet the held-out evidence gate. Keep the result as a research record."),
        "",
        f"The 143,073-parameter model completed {run['completed']:,} of 8,544 updates on {run['device'].upper()}. Paris4 contributed 1,068 training crops and PHerc0139 contributed 57. The optimizer alternated between acquisitions and checkpoint selection used acquisition-balanced validation loss. The 16 held-out PHerc1667 crops came from windings w029 and w031 and contained 1,663 labeled ink sites and 6,070 labeled blanks. The evaluator froze score thresholds on validation data from the two training acquisitions before scoring the withheld scroll.",
        "", "| Method | Point AP | Crop-balanced AP | Recall | False positive rate |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, name in names.items():
        s = scores[key]
        lines.append(f"| {name} | {s['ap']:.3f} | {s['crop_balanced_ap']:.3f} | {s['recall']:.3f} | {s['fpr']:.3f} |")
    low, high = comparisons[strongest]["percentiles_2_5_and_97_5"]
    delta = mixed["crop_balanced_ap"] - scores[strongest]["crop_balanced_ap"]
    lines.extend([
        "", f"Crop-balanced AP changed by {delta:+.3f} against the strongest pooled control, {names[strongest]}, with a paired crop-resampling interval of [{low:+.3f}, {high:+.3f}]. The resampling preserved winding membership. Both windings contain correlated sites, and a two-winding sample from one scroll gives limited evidence about other scrolls. This experiment measures voxel-level transfer. It does not establish readable letters or challenge eligibility.",
    ])
    if run["device"] == "cuda":
        lines.extend([
            "", "This GPU run replicates the fixed CPU protocol on the same data. PHerc1667 was excluded from all fitting. Its CPU-run scores were already known, so this replication does not provide a new independent test scroll. [CPU comparison](../2026-12-29-mixed-result/README.md)",
        ])
    lines.extend(["", "[Protocol and reproduction](../../MULTISCROLL.md) · [Data and registration preflight](../2026-12-29-mixed-preflight/README.md)", ""])
    (directory / "README.md").write_text("\n".join(lines))
    print("SUBMISSION_DRAFT_READY" if supported else "PRIVATE_RESEARCH_RECORD_READY")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)
