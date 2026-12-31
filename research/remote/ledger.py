"""Local provenance export for direct-point runs. No publishing or submission."""

import argparse, csv, json
from pathlib import Path
import torch
import paris
from ready import audit
from resume import digest
from ink import InkNet


def export(manifest, checkpoint, out):
    checks = audit(manifest)
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved["manifest_sha256"] != checks["manifest_sha256"]:
        raise ValueError("checkpoint source mismatch")
    net = InkNet()
    net.load_state_dict(saved["model"])
    if any(not t.isfinite().all() for t in net.parameters()):
        raise ValueError("nonfinite weights")
    rows = list(map(json.loads, manifest.read_text().splitlines()))
    evaluation = json.loads(Path(__file__).with_name("evaluation.json").read_text())
    excluded = {
        v for r in evaluation["scans"] for v in [r["original"], *r["other_ids"]]
    }
    if paris.VOL in excluded or any(r["volume"] != paris.VOL for r in rows):
        raise ValueError("unapproved volume")
    out.mkdir(exist_ok=False)
    with (out / "regions.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "object",
                "volume",
                "role",
                "pool",
                "voxel_um",
                "z0_L1",
                "y0_L1",
                "x0_L1",
                "z1_L1",
                "y1_L1",
                "x1_L1",
                "ink_sites",
                "blank_sites",
                "record_sha256",
            ]
        )
        for row in rows:
            lo = row["level1_origin_zyx"]
            hi = [v + paris.SIDE * row["pool"] for v in lo]
            writer.writerow(
                [
                    "PHercParis4",
                    row["volume"],
                    row["split"],
                    row["pool"],
                    row["um"],
                    *lo,
                    *hi,
                    row["positives"],
                    row["blanks"],
                    row["sha256"],
                ]
            )
    meta = dict(
        source=paris.URL,
        labels=paris.LABEL,
        labels_sha256=paris.SHA,
        coordinates="Level 1 ZYX boxes, lower inclusive and upper exclusive. Multiply endpoints by two for level 0 voxel index ranges.",
        coverage="All prepared regions, including validation and test. Train rows conservatively include every eligible training crop, even if stopped early.",
        model_sha256=digest(checkpoint.read_bytes()),
        step=saved["step"],
        mode=saved["mode"],
        checks=checks,
        regions_sha256=digest((out / "regions.csv").read_bytes()),
        status="private provenance only, not a release or eligibility certificate",
    )
    (out / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("manifest", "checkpoint", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    export(args.manifest, args.checkpoint, args.out)
