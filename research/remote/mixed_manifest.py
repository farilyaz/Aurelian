"""Combine two verified remote datasets without duplicating the CT payload."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import paris
from register import NATIVE, SPLITS
from train_ink import validate

NATIVE_VOLUME = "20250728140407"


def build(paris_manifest, native_manifest, target):
    parts = []
    for volume, path in ((paris.VOL, paris_manifest), (NATIVE_VOLUME, native_manifest)):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        validate(rows)
        for row in rows:
            if row["volume"] != volume:
                raise ValueError("unexpected source manifest")
            src = path.parent / row["file"]
            if src.is_symlink() or not src.is_file():
                raise ValueError("invalid sample path")
            if hashlib.sha256(src.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"changed input {row['file']}")
            if volume == NATIVE_VOLUME:
                segment = row["segment"]
                if row["split"] != SPLITS[segment]:
                    raise ValueError("native split assignment changed")
                proof = (path.parent / (segment + ".json")).read_bytes()
                report = json.loads(proof)
                if (
                    row["registration_sha256"] != hashlib.sha256(proof).hexdigest()
                    or report["passed"] is not True
                    or report["mesh"] != row["mesh"]
                    or report["mesh"] not in NATIVE[segment]["meshes"]
                ):
                    raise ValueError("unverified native registration")
            parts.append((src, {**row, "file": f"{volume}-{row['file']}"}))
    rows = [row for _, row in parts]
    validate(rows)
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "assembled"
        staging.mkdir()
        for source, row in parts:
            (staging / row["file"]).hardlink_to(source)
        manifest = staging / "manifest.jsonl"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
        (staging / "sources.json").write_text(
            json.dumps(
                {
                    volume: hashlib.sha256(p.read_bytes()).hexdigest()
                    for volume, p in (
                        (paris.VOL, paris_manifest),
                        (NATIVE_VOLUME, native_manifest),
                    )
                },
                indent=2,
            )
            + "\n"
        )
        staging.rename(target)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("paris_manifest", "native_manifest", "target"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    rows = build(args.paris_manifest, args.native_manifest, args.target)
    for volume in (paris.VOL, NATIVE_VOLUME):
        for split in ("train", "val", "test"):
            records = [r for r in rows if r["volume"] == volume and r["split"] == split]
            print(
                volume,
                split,
                len(records),
                sum(r["positives"] for r in records),
                sum(r["blanks"] for r in records),
            )
