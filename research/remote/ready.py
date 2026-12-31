"""Offline host and dataset verification. Does not spend money or start a GPU."""

import argparse, json, sys, shutil, platform, importlib.metadata as pkg
from pathlib import Path
import torch
import paris
from train_ink import validate, sample, InkNet
from resume import digest, encode

HERE = Path(__file__).resolve().parent


def host(root):
    req = (HERE / "requirements-cpu.txt").read_text().splitlines()
    deps = {}
    for line in req:
        if "==" not in line:
            continue
        name, want = line.split("==")
        try:
            got = pkg.version(name)
        except pkg.PackageNotFoundError:
            got = "missing"
        if want != got:
            deps[name] = {"required": want, "found": got}
    return dict(
        platform=platform.system(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        parameter_count=sum(p.numel() for p in InkNet().parameters()),
        free_bytes=shutil.disk_usage(root).free,
        version_differences=deps,
        linux=sys.platform == "linux",
        torch_cpu_smoke_required=True,
    )


def audit(manifest):
    rows = list(map(json.loads, manifest.read_text().splitlines()))
    validate(rows)
    base = manifest.parent
    report = json.loads((base / "plan.json").read_text())
    scale = rows[0]["pool"]
    if (
        report["labels"] != paris.LABEL
        or report["sha256"] != paris.SHA
        or report["source"] != paris.URL
        or report["scale"] != scale
    ):
        raise ValueError("source mismatch")
    stats = report["inventory"]
    raw_ids = set()
    planned = []
    for row in rows:
        if not row.get("component_ids") or row["bag_layout"] != "center-first":
            raise ValueError("need current Paris4 records")
        x, p, n = sample(base, row, "cpu")
        key = digest(x.numpy().tobytes())
        if key in raw_ids:
            raise ValueError("duplicate CT bytes")
        raw_ids.add(key)
        if float(x.float().std()) < 1:
            raise ValueError("constant CT")
        sites = {i: 1 for i in p[:, 0].tolist()} | {i: 0 for i in n.tolist()}
        if digest(encode(sites)) != row["site_sha256"]:
            raise ValueError("label or site drift")
        planned.append(
            {
                k: v
                for k, v in row.items()
                if k not in ["file", "sha256", "blanks", "positives", "site_sha256"]
            }
            | dict(sites=sites)
        )
    if report["id"] != digest(
        encode(
            dict(
                version=2,
                source=paris.URL,
                labels=paris.SHA,
                scale=scale,
                rows=planned,
                info=stats,
            )
        )
    ):
        raise ValueError("plan mismatch")
    for k, v in paris.inventory(planned).items():
        if v != stats[k]:
            raise ValueError("counts mismatch")
    warnings = []
    for split, g in stats["splits"].items():
        if min(g["ink"], g["blank"]) == 0:
            raise ValueError("missing class")
        if min(g["ink_crops"], g["blank_crops"]) < 5:
            warnings.append(split + " has fewer than five crops supporting a class")
        if g["largest_crop_fraction"] > 0.25:
            warnings.append(split + " is dominated by one crop")
        if g["near_face"] > 0.4 * (g["ink"] + g["blank"]):
            warnings.append(split + " has many sites near a crop edge")
    if stats["original_points"] != sum(
        stats[k]
        for k in (
            "purged_points",
            "conflicting_points",
            "linked_purge",
            "retained_points",
        )
    ):
        raise ValueError("point ledger")
    return dict(
        manifest_sha256=digest(manifest.read_bytes()),
        rows=len(rows),
        warnings=warnings,
        inventory=stats,
        integrity="passed",
        gpu_authorized=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--manifest", type=Path)
    cli.add_argument("--scratch", type=Path, default=Path.cwd())
    args = cli.parse_args()
    torch.set_num_threads(2)
    result = host(args.scratch)
    if args.manifest:
        result["data"] = audit(args.manifest)
    print(json.dumps(result, indent=2))
    if (
        not result["linux"]
        or result["version_differences"]
        or result.get("data", {}).get("warnings")
    ):
        sys.exit(2)
