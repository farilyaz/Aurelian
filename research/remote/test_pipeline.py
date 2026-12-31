"""Exercise the mounted-source workflow entirely with temporary invented arrays."""

import json, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np, tifffile, zarr
import prepare, propose
from train_ink import validate, sample


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        s3 = root / "ct"
        hf = root / "labels"
        review = root / "review"
        reports = root / "reports"
        review.mkdir()
        rng = np.random.default_rng(712)
        raw = rng.integers(0, 256, (120, 144, 960), dtype="u1")

        def save(path, data):
            arr = zarr.open_array(
                str(path),
                mode="w",
                shape=data.shape,
                chunks=data.shape,
                compressor=None,
                dtype=data.dtype,
                cache_metadata=True,
            )
            arr[:] = data

        save(s3 / "raw/0", raw)
        entries = {}
        r, c = np.indices((16, 16))
        for i, name in enumerate(prepare.SPLITS):
            off = i * 200 + 5
            grid = np.stack(
                (c * 8 + off, r * 8 + 5, np.full_like(r, 60)), axis=-1
            ).astype("f4")
            meshes = [name + "/a", name + "/b"]
            for folder, g in zip(meshes, [grid, grid + [4, 1, 0]]):
                (s3 / folder).mkdir(parents=True)
                for a, v in zip("xyz", g.transpose(2, 0, 1)):
                    tifffile.imwrite(s3 / folder / (a + ".tif"), v.astype("f4"))
            # Average four corners for the independent half-pixel planar render.
            surf = (
                sum(
                    raw[46:74, 5 + j : 133 + j, off + k : off + 128 + k].astype("f4")
                    for j in (0, 1)
                    for k in (0, 1)
                )
                / 4
            )
            save(s3 / name / "render/0", surf.astype("u1"))
            mask = np.zeros_like(surf, dtype="u1")
            mask[14, 44:84, 44:84] = 1
            ink = np.zeros_like(mask)
            ink[14, 55:71, 63:67] = 255
            save(hf / name / "label/0", ink)
            save(hf / name / "mask/0", mask)
            np.save(review / (name + ".npy"), mask[14])
            entries[name] = dict(
                surface=name + "/render",
                inklabels_shape=list(surf.shape),
                meshes=meshes,
                inklabels=name + "/label/0/.zarray",
                supervision_mask=name + "/mask/0/.zarray",
                validation_mask=None,
            )
        doc = dict(raw="raw", metadata={"shape": list(raw.shape)}, sha256="fixture")
        with (
            patch.dict(prepare.NATIVE, entries, clear=True),
            patch.dict(prepare.DOC, doc, clear=True),
        ):
            args = SimpleNamespace(
                s3=s3, out=reports, segments=list(entries), hf=None, review=None
            )
            prepare.execute(args)
            propose.execute(
                SimpleNamespace(s3=s3, hf=hf, reports=reports, review=review, limit=1)
            )
            args.out = root / "records"
            args.hf = hf
            args.review = review
            prepare.execute(args)
            rows = list(
                map(json.loads, (args.out / "manifest.jsonl").read_text().splitlines())
            )
            validate(rows)
            assert len(rows) == 5
            for row in rows:
                x, p, n = sample(args.out, row, "cpu")
                assert (
                    p.shape[0] > 0
                    and n.numel() > 0
                    and tuple(x.shape) == (1, 1, 96, 96, 96)
                )
            print("synthetic registration to five verified records passed")


if __name__ == "__main__":
    main()
