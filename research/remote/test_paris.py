"""No network. End-to-end invented VC3D source and deterministic 3D chunk service."""

import hashlib, json, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import paris
from rotations import ROTATIONS, rotate
from train_ink import validate, run
from compare import compare


def fake_doc():
    pos = {}
    neg = {}
    for j in range(18):
        z = 384 + 960 * j
        for i, group in enumerate([neg, pos]):
            q = np.array([106 + i, 106, z], float)
            group[str(j * 2 + i + 1)] = {"p": (2 * q + 0.5).tolist()}
    return dict(
        vc_pointcollections_json_version=1,
        vc_open_data_source_coordinate_level=0,
        vc_open_data_source_coordinate_scale_factor=1,
        vc_open_data_coordinate_space="PHercParis4/20260411134726@L0",
        collections={
            "1": dict(name="ink", points=pos),
            "2": dict(name="noink", points=neg),
        },
    )


def main():
    from budget import estimate

    assert estimate(0.8, 5, 2, 1000)["steps_each"] == 10800
    assert estimate(0.4, 10, 2, 1000)["paid_minutes"] == 600
    try:
        estimate(0.8, 5, 0.01, 1000)
    except ValueError:
        pass
    else:
        raise AssertionError("infeasible plan accepted")
    torch.set_num_threads(2)
    x = torch.arange(125).reshape(1, 1, 5, 5, 5)
    p = torch.tensor([[2, 24, -1], [60, 65, 124]])
    n = torch.tensor([83, 98])
    seen = set()
    for i in range(len(ROTATIONS)):
        a, b, c = rotate(x, p, n, i)
        seen.add(a.numpy().tobytes())
        assert torch.equal(a.flatten()[b[b >= 0]], p[p >= 0]) and b[0, 2] == -1
        assert torch.equal(a.flatten()[c], n)
    assert len(seen) == 24
    pts = paris.parse(fake_doc())
    assert pts[1][0].tolist() == [384, 106, 106]
    rows, stats = paris.plan(pts)
    validate(rows)
    assert set(r["split"] for r in rows) == {"train", "val", "test"}
    coarse, _ = paris.plan(pts, 2)
    assert not coarse  # opposite labels fall into same pooled voxel

    def chunk(ijk):
        z, y, x = np.ogrid[:128, :128, :128]
        return (
            (z + 3 * y + 5 * x + 128 * (ijk[0] + 3 * ijk[1] + 5 * ijk[2])) % 251
        ).astype("u1")

    r = rows[0]
    raw = paris.extract(r, chunk)["raw"]
    z, y, x = r["origin_zyx"]
    assert raw[-1, -1, -1] == (z + 3 * y + 5 * x + 95 * 9) % 251
    pooled = paris.extract(
        dict(pool=2, level1_origin_zyx=[96, 96, 96], sites={5: 1}), chunk
    )["raw"]
    assert pooled[0, 0, 0] == np.rint(chunk((0, 0, 0))[96:98, 96:98, 96:98].mean())
    doc = json.dumps(fake_doc()).encode()

    def fake_fetch(url, limit):
        if url == paris.LABEL:
            return doc
        if url.endswith(".zarray"):
            return json.dumps(
                dict(
                    shape=list(paris.SHAPE),
                    chunks=[128] * 3,
                    dtype="|u1",
                    compressor=None,
                    filters=None,
                    dimension_separator="/",
                    order="C",
                )
            ).encode()
        return chunk(tuple(map(int, url.split("/")[-3:]))).tobytes()

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        out = base / "out"
        with (
            patch.object(paris, "SHA", hashlib.sha256(doc).hexdigest()),
            patch.object(
                paris,
                "DESCRIPTOR_SHA",
                hashlib.sha256(fake_fetch(paris.URL + ".zarray", 16384)).hexdigest(),
            ),
            patch.object(paris, "fetch", fake_fetch),
            patch.object(sys, "argv", ["paris.py", str(out), "--max-gib", "1"]),
        ):
            with patch.object(paris, "DESCRIPTOR_SHA", "bad"):
                try:
                    paris.main(expected=(36, 18))
                except ValueError as exc:
                    assert "pinned metadata" in str(exc)
                else:
                    raise AssertionError("changed descriptor")
            paris.main(expected=(36, 18))
            m = out / "manifest.jsonl"
            for mode in ("center", "rotate"):
                run(m, base / mode, 1, 2, "cpu", mode)
            files = (m, base / "center/best.pt", base / "rotate/best.pt")
            lock = base / "lock.json"
            results = compare(*files, freeze=lock)
            try:
                compare(*files, split="test")
            except ValueError:
                pass
            else:
                raise AssertionError("unlocked test allowed")
            tested = compare(*files, split="test", freeze=lock)
            assert (
                tested["segments"]["Paris4-test"]["rotate"]["frozen_cut"]
                == results["cuts"]["rotate"]
            )
            assert tested["selected"] == results["selected"]
            assert results["segments"]["Paris4-val"]["rotate"]["n"] > 0
            from ledger import export
            from checkpoint_gate import check

            chosen = base / results["selected"] / "best.pt"
            assert check(m, chosen, lock)["best_step"] == 1
            try:
                check(m, next(f for f in files[1:] if f != chosen), lock)
            except ValueError:
                pass
            else:
                raise AssertionError("unselected checkpoint accepted")

            export(m, base / "rotate/best.pt", base / "ledger")
            assert len((base / "ledger/regions.csv").read_text().splitlines()) == 17
            print("synthetic paired scoring and 24 rotations passed")


if __name__ == "__main__":
    main()
