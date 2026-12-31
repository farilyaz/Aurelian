"""Metadata plan, synthetic output completeness and CPU reference checks."""

import hashlib, json, tempfile
from pathlib import Path
import numpy as np, zarr
from stream import verify_source, plan
from five import panel, verify
from panel_runner import command


def main():
    probe = panel("probe")
    assert probe == json.loads(Path(__file__).with_name("five-probe.json").read_text())
    assert probe["totals"]["executed_tiles"] == 550
    assert panel("upper", all_scans=True)["totals"]["unique_tiles"] == 16422821
    assert panel("strip")["totals"]["executed_tiles"] == 30096
    for r in probe["regions"]:
        assert r["read_bounds"][0][0] >= 2 * r["shape"][0] / 3
        cmd = command(r, Path("/ct"), Path("frozen.pt"), Path("screen"))
        assert "--execute" not in cmd and cmd[2].startswith(
            "/ct/" + r["scroll"] + "/volumes/" + r["id"]
        )
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        ckpt = d / "dummy"
        ckpt.write_bytes(b"synthetic")
        sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        for i, r in enumerate(probe["regions"]):
            fields = plan([96] * 3, [[0, 4]] * 3, block=8)
            fields["source_metadata_sha256"] = r["metadata_sha256"]
            r.update(fields)
            out = zarr.open_array(
                str(d / (r["scroll"] + ".zarr")),
                mode="w-",
                shape=(4, 4, 4),
                chunks=(4, 4, 4),
                dtype="f4",
            )
            out[:] = 0.5
            out.attrs.update(
                complete=True,
                checkpoint=sha,
                voxel_um=r["um"],
                plan=fields,
                elapsed_seconds=1,
            )
        assert verify(probe, d, ckpt)["n"] == 5
        out.attrs["checkpoint"] = "wrong"
        try:
            verify(probe, d, ckpt)
        except ValueError:
            pass
        else:
            raise AssertionError("wrong checkpoint accepted")
        out.attrs["checkpoint"] = sha
        del out.chunk_store[out._chunk_key((0, 0, 0))]
        try:
            verify(probe, d, ckpt)
        except ValueError:
            pass
        else:
            raise AssertionError("missing output accepted")
        src = zarr.zeros((128, 128, 128), chunks=(64, 64, 64), dtype="u1")
        try:
            verify_source(src, fields)
        except ValueError:
            pass
        else:
            raise AssertionError("missing input accepted")
        src[:] = 1
        verify_source(src, fields)
        from inspect_panel import inspect

        fields["scroll"] = "fixture"

        raw = zarr.zeros(
            (128, 128, 128), chunks=(128, 128, 128), compressor=None, dtype="u1"
        )
        raw[:] = 1
        tmp = zarr.zeros((4, 4, 4), dtype="f4")
        assert inspect(raw, tmp, fields)["constant"]
        raw[0, 0, 0] = 2
        tmp[0, 0, 0] = 0.5
        assert not inspect(raw, tmp, fields)["constant"]
        tmp[0, 0, 0] = np.nan
        try:
            inspect(raw, tmp, fields)
        except ValueError:
            pass
        else:
            raise AssertionError("NaN accepted")
    print("panel plans, source coverage and five-output validation passed")


if __name__ == "__main__":
    main()
