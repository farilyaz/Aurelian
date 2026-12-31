"""CPU only. Plan by default, execute one explicitly named stage on approved local mounts."""

import argparse, hashlib, json, sys, subprocess, shutil, math
from pathlib import Path
from five import panel, verify

ROOT = Path(__file__).resolve().parent


def command(r, mount, checkpoint, out, execute=False):
    rel = r["source"].split(".amazonaws.com/")[1].removesuffix("/.zarray")
    cmd = [
        sys.executable,
        str(ROOT / "stream.py"),
        str(mount / rel),
        str(checkpoint),
        str(out / (r["scroll"] + ".zarr")),
        "--um",
        str(r["um"]),
        "--source-sha256",
        r["metadata_sha256"],
    ]
    for name, span in zip("zyx", r["roi"]):
        cmd += ["--" + name, *map(str, span)]
    cmd += [
        "--max-tiles",
        str(r["executed_tiles"]),
        "--max-cold-gib",
        str(r["uncached_source_bytes"] / 2**30),
        "--max-output-gib",
        str(r["padded_output_bytes"] / 2**30),
    ]
    return cmd + (["--execute"] if execute else [])


def main():
    c = argparse.ArgumentParser()
    for arg in ("mount", "checkpoint", "output"):
        c.add_argument(arg, type=Path)
    c.add_argument("--stage", choices=("probe", "strip"), default="probe")
    c.add_argument("--execute", action="store_true")
    c.add_argument("--max-tiles", type=int, default=600)
    c.add_argument("--max-cold-gib", type=float, default=6)
    c.add_argument("--max-output-gib", type=float, default=0.5)
    c.add_argument("--checkpoint-sha256")
    a = c.parse_args()
    spec = panel(a.stage)
    totals = spec["totals"]
    print(json.dumps(totals), flush=True)
    if not a.execute:
        for r in spec["regions"]:
            print(json.dumps(command(r, a.mount, a.checkpoint, a.output)))
        return
    if sys.platform != "linux":
        c.error("remote Linux host only")
    if (
        not a.checkpoint_sha256
        or hashlib.sha256(a.checkpoint.read_bytes()).hexdigest() != a.checkpoint_sha256
    ):
        c.error("supply the verified checkpoint hash")
    if (
        not all(math.isfinite(v) and v > 0 for v in [a.max_cold_gib, a.max_output_gib])
        or totals["executed_tiles"] > a.max_tiles
        or totals["uncached_source_bytes"] > a.max_cold_gib * 2**30
        or totals["padded_output_bytes"] > a.max_output_gib * 2**30
    ):
        c.error("panel exceeds budget")
    if (
        shutil.disk_usage(a.output.parent).free
        < totals["padded_output_bytes"] * 1.1 + 2**30
    ):
        c.error("disk")
    if a.output.exists():
        c.error("choose fresh output directory")
    for r in spec["regions"]:
        subprocess.run(command(r, a.mount, a.checkpoint, a.output), check=True)
    a.output.mkdir()
    (a.output / "plan.json").write_text(json.dumps(spec, indent=2))
    for r in spec["regions"]:
        subprocess.run(command(r, a.mount, a.checkpoint, a.output, True), check=True)
    result = verify(spec, a.output, a.checkpoint)
    (a.output / "completed.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
