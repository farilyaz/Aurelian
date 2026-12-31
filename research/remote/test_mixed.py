import json
import hashlib
import tempfile
from pathlib import Path
import numpy as np
import torch
import paris
from register import NATIVE
from mixed_manifest import build
from train_ink import run, validate


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for k, volume in enumerate((paris.VOL, "20250728140407")):
            folder = root / volume
            folder.mkdir()
            rows = []
            for i, split in enumerate(("train", "val")):
                file = folder / f"{i}.npz"
                np.savez(
                    file,
                    raw=np.random.default_rng(k * 4 + i).integers(
                        0, 256, (96,) * 3, dtype="u1"
                    ),
                    bags=np.array([[150]]),
                    blank=np.array([300]),
                )
                origin = [i * 384, 0, 0]
                row = dict(
                    file=file.name,
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    split=split,
                    volume=volume,
                    origin_zyx=origin,
                    positives=1,
                    blanks=1,
                    bag_layout="center-first",
                )
                if k == 0:
                    row.update(
                        pool=2,
                        um=9.6,
                        labels_sha256=paris.SHA,
                        segment="Paris4-" + split,
                        level1_origin_zyx=[v * 2 for v in origin],
                        point_ids=[i * 2 + 1, i * 2 + 2],
                    )
                else:
                    segment = ("w035", "w041")[i]
                    mesh = NATIVE[segment]["meshes"][0]
                    evidence = json.dumps(dict(passed=True, mesh=mesh)).encode()
                    (folder / (segment + ".json")).write_bytes(evidence)
                    row.update(
                        segment=segment,
                        mesh=mesh,
                        registration_checked=True,
                        registration_sha256=hashlib.sha256(evidence).hexdigest(),
                    )
                rows.append(row)
            (folder / "manifest.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
        combined = root / "combined"
        rows = build(
            root / paris.VOL / "manifest.jsonl",
            root / "20250728140407" / "manifest.jsonl",
            combined,
        )
        assert len(rows) == 4
        assert (combined / rows[0]["file"]).stat().st_ino == (
            root / paris.VOL / "0.npz"
        ).stat().st_ino
        bad = [dict(r) for r in rows]
        bad[-1]["origin_zyx"] = [0, 0, 0]
        try:
            validate(bad)
        except ValueError as e:
            assert "leakage" in str(e)
        else:
            raise AssertionError("same volume leakage accepted")
        result = run(combined / "manifest.jsonl", root / "run", 2, 3, "cpu", "center")
        assert result["source_updates"] == {paris.VOL: 1, "20250728140407": 1}
        from compare import compare

        other = run(combined / "manifest.jsonl", root / "rotate", 2, 3, "cpu", "rotate")
        assert other["source_updates"] == result["source_updates"]
        report = compare(
            combined / "manifest.jsonl",
            root / "run/best.pt",
            root / "rotate/best.pt",
            freeze=root / "freeze.json",
        )
        assert set(report["segments"]) == {paris.VOL, "20250728140407"}
        assert report["selected"] in {"center", "rotate"}
        print(
            "Mixed provenance, balanced updates, spatial leakage and validation freeze passed"
        )


if __name__ == "__main__":
    main()
