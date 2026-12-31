"""Offline tests on invented data. Never opens a scan or uses a GPU."""

import tempfile, subprocess, sys, json
from pathlib import Path
import numpy as np
import torch, zarr
from infer import InkNet, predict
from stream import plan, run, layout, macs, FORMATS


class Local(torch.nn.Module):
    def forward(self, x):
        return (
            x[:, 0].float() - x.float().mean((1, 2, 3, 4))[:, None, None, None]
        ) / 31


class Once:
    def __init__(self, shape, dtype):
        self.a = np.empty(shape, dtype)
        self.written = np.zeros(shape, bool)
        self.dtype = self.a.dtype
        self.shape = self.a.shape

    def __setitem__(self, k, v):
        assert not self.written[k].any()
        self.written[k] = True
        self.a[k] = v

    def __getitem__(self, k):
        raise AssertionError("readback forbidden")


def evaluate(net, x, roi, mode="blend", batch=1, block=288, fmt="f32"):
    settings = plan(x.shape, roi, mode, block, batch, fmt)
    out = Once(settings["extent"], FORMATS[fmt])
    counts = run(net, x, out, settings)
    assert out.written.all()
    result = out.a.astype("f4") / (255 if fmt == "u8" else 1)
    return result, counts


def main():
    torch.set_num_threads(2)
    torch.manual_seed(54)
    rng = np.random.default_rng(682)
    model = Local()
    x = rng.integers(0, 256, (256, 151, 178), dtype="u1")
    roi = [[3, 250], [3, 139], [11, 155]]
    reference = np.empty((247, 136, 144), "f4")
    predict(model, x, reference, *roi[0], yx=roi[1:])
    result, stats = evaluate(model, x, roi, batch=1, block=77)
    assert np.array_equal(reference, result)
    print("irregular ROI exact, counts", stats, flush=True)
    for mode in ("blend", "core", "sparse"):
        for n in (96, 97, 143, 144, 169, 240, 291, 512):
            covered = np.zeros(n, "i4")
            for i, a, b in layout(n, 2, n - 2, mode):
                assert i <= a < b <= i + 96
                covered[a:b] += 1
            assert (covered[2:-2] >= 1).all()
            if mode != "blend":
                assert (covered[2:-2] == 1).all()
        a, _ = evaluate(model, x, roi, mode, 2, 288)
        b, _ = evaluate(model, x, roi, mode, 1, 97)
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=0)
    y = rng.integers(0, 256, (96, 96, 183), dtype="u1")
    y[:, :, :96] = 0
    roi = [[0, 96], [0, 96], [0, 183]]
    net = InkNet().eval()
    count = [0]

    def hook(m, args, out):
        count[0] += out.numel() * m.in_channels * int(np.prod(m.kernel_size))

    handles = [
        m.register_forward_hook(hook)
        for m in net.modules()
        if isinstance(m, torch.nn.Conv3d)
    ]
    ref = np.empty_like(y, dtype="f4")
    predict(net, y, ref, 0, 96)
    assert count[0] == 3 * macs()
    for h in handles:
        h.remove()
    metrics = {}
    for mode, batch, fmt in [
        ("blend", 1, "f32"),
        ("blend", 2, "f32"),
        ("blend", 1, "f16"),
        ("blend", 1, "u8"),
        ("core", 1, "f32"),
        ("sparse", 1, "f32"),
    ]:
        r, counts = evaluate(net, y, roi, mode, batch, 288, fmt)
        diff = abs(ref - r)
        metrics[f"{mode}-{batch}-{fmt}"] = {
            "max": float(diff.max()),
            "mean": float(diff.mean()),
            "tiles": counts["tiles"],
        }
        if mode == "blend":
            bound = {
                "u8": 0.5 / 255 + 1e-6,
                "f16": 2**-12 + 1e-6,
                "f32": 0 if batch == 1 else 1e-4,
            }[fmt]
            assert diff.max() <= bound, (mode, batch, fmt, diff.max())
        else:
            assert diff.max() > 1e-4
    print(json.dumps(metrics, indent=2), flush=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        zarr.save(str(root / "source"), y)
        torch.save({"model": net.state_dict()}, root / "weights")
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("stream.py")),
            str(root / "source"),
            str(root / "weights"),
            str(root / "out"),
            "--z",
            "0",
            "96",
            "--um",
            "9.362",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert (
            json.loads(p.stdout)["executed_tiles"] == 3 and not (root / "out").exists()
        )
        for args in (
            ["--max-cold-gib", ".00001"],
            ["--source-sha256", "bad"],
            ["--max-tiles", "1"],
            ["--max-output-gib", ".0001"],
            ["--max-ram-gib", ".001"],
            ["--um", "27"],
        ):
            bad = subprocess.run(cmd + ["--execute"] + args, capture_output=True)
            assert bad.returncode != 0 and not (root / "out").exists()
        subprocess.run(cmd + ["--execute"], stdout=subprocess.DEVNULL, check=True)
        actual = zarr.open_array(str(root / "out"), mode="r")
        assert actual.attrs["complete"] and np.array_equal(actual[:], ref)
        print("reference parity, CLI dry run, physical and resource limits passed")


if __name__ == "__main__":
    main()
