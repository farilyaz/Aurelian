"""Plan and verify five fixed scan regions without network or model access."""

from pathlib import Path
import argparse, json, math, hashlib
from stream import plan

HERE = Path(__file__).resolve().parent
SCANS = json.loads((HERE / "evaluation.json").read_text())["scans"]
PANEL = ["PHerc0125", "PHerc0191", "PHerc0211", "PHerc0268", "PHerc0800"]


def region(r, stage):
    z, y, x = r["shape_zyx"]
    if stage == "upper":
        return [[2 * z // 3, z], [0, y], [0, x]]
    # Predeclared geometric probes, unrelated to labels or predictions.
    sizes = {"probe": (256, 256, 256), "strip": (512, 512, 4096)}[stage]
    center = [5 * z // 6, 7 * y // 10, x // 2]
    roi = [[c - n // 2, c + n // 2] for c, n in zip(center, sizes)]
    assert roi[0][0] >= math.ceil(2 * z / 3)
    return roi


def panel(stage, mode="blend", block=288, batch=1, fmt="f32", all_scans=False):
    out = []
    for r in SCANS:
        if not all_scans and r["scroll"] not in PANEL:
            continue
        roi = region(r, stage)
        details = plan(r["shape_zyx"], roi, mode, block, batch, fmt)
        assert r["um"] * 96 <= 2500 and r["dtype"] == "|u1" and not r["allow_training"]
        out.append(
            dict(
                scroll=r["scroll"],
                id=r["original"],
                source=r["source"],
                um=r["um"],
                shape=r["shape_zyx"],
                metadata_sha256=r["sha256"],
                **details,
            )
        )
    assert len(out) == (13 if all_scans else 5)
    totals = {
        k: sum(o[k] for o in out)
        for k in (
            "unique_tiles",
            "executed_tiles",
            "batches",
            "output_bytes",
            "padded_output_bytes",
            "input_tile_bytes",
            "unique_source_bytes",
            "uncached_source_bytes",
            "mac_total",
        )
    }
    totals.update(
        peak_planning_bytes=max(o["ram_planning_bytes"] for o in out) + 128 * 2**20,
        peak_accumulator_bytes=max(o["accumulator_bound_bytes"] for o in out),
    )
    return dict(stage=stage, totals=totals, regions=out)


def verify(spec, root, checkpoint):
    import zarr

    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    sec = 0
    for r in spec["regions"]:
        target = zarr.open_array(str(root / (r["scroll"] + ".zarr")), mode="r")
        a = target.attrs.asdict()
        if (
            a.get("complete") != True
            or a["checkpoint"] != sha
            or a["voxel_um"] != r["um"]
            or a["plan"]["source_metadata_sha256"] != r["metadata_sha256"]
            or list(target.shape) != r["extent"]
        ):
            raise ValueError("incomplete or wrong output")
        if any(
            a["plan"][k] != r[k]
            for k in [
                "roi",
                "mode",
                "fmt",
                "block",
                "batch",
                "executed_tiles",
                "output_chunks",
            ]
        ):
            raise ValueError("inconsistent panel")
        if target.nchunks_initialized != target.nchunks:
            raise ValueError("missing output chunks")
        sec += a["elapsed_seconds"]
    return dict(
        checkpoint_sha256=sha,
        seconds=sec,
        n=len(spec["regions"]),
        status="metadata and presence only",
    )


def table():
    for stage in ("probe", "strip", "upper"):
        for mode, block, batch, fmt in [
            ("blend", 288, 1, "f32"),
            ("blend", 512, 2, "f16"),
            ("core", 288, 1, "u8"),
            ("sparse", 288, 1, "u8"),
        ]:
            t = panel(stage, mode, block, batch, fmt)["totals"]
            print(
                stage,
                mode,
                block,
                fmt,
                *[t[k] for k in ("unique_tiles", "executed_tiles", "batches")],
                *[
                    round(t[k] / 2**30, 3)
                    for k in (
                        "unique_source_bytes",
                        "uncached_source_bytes",
                        "output_bytes",
                        "padded_output_bytes",
                        "peak_planning_bytes",
                    )
                ],
                round(t["mac_total"] / 1e12, 3),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--table", action="store_true")
    cli.add_argument("--stage", choices=["probe", "strip", "upper"], default="probe")
    cli.add_argument("--verify", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--tiles-per-sec", type=float)
    a = cli.parse_args()
    if a.table:
        table()
    else:
        spec = panel(a.stage)
        if a.verify:
            if not a.checkpoint:
                cli.error("supply --checkpoint")
            spec["presence"] = verify(spec, a.verify, a.checkpoint)
        if a.tiles_per_sec is not None:
            if not math.isfinite(a.tiles_per_sec) or a.tiles_per_sec <= 0:
                cli.error("invalid speed")
            spec["estimated_hours"] = (
                spec["totals"]["executed_tiles"] / a.tiles_per_sec / 3600
            )
        print(json.dumps(spec, indent=2))
