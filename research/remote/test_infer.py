import tempfile, subprocess, sys
from pathlib import Path
import torch, numpy as np, zarr
from infer import predict, InkNet


class Identity(torch.nn.Module):
    def forward(self, x):
        return x[:, 0].float() / 100


def main():
    torch.set_num_threads(2)
    x = np.random.default_rng(7).integers(0, 256, (110, 99, 122), dtype="u1")
    out = np.empty((18, 99, 122), "f4")
    predict(Identity(), x, out, 40, 58)
    err = np.max(abs(out - torch.sigmoid(torch.tensor(x[40:58]) / 100).numpy()))
    assert err < 1e-6
    print("blend error", err)

    class Local(torch.nn.Module):
        def forward(self, x):
            return (x[:, 0].float() - x.float().mean()) / 100

    full = np.empty(x.shape, "f4")
    predict(Local(), x, full, 0, len(x))
    cut = np.empty((15, 14, 23), "f4")
    predict(Local(), x, cut, 4, 19, yx=[(6, 20), (92, 115)])
    np.testing.assert_allclose(cut, full[4:19, 6:20, 92:115], atol=1e-6)
    predict(Local(), np.zeros_like(x), cut, 4, 19, yx=[(6, 20), (92, 115)])
    np.testing.assert_allclose(cut, 0.5, atol=1e-6)
    print("global tile alignment and zero-crop reuse passed")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        zarr.save(str(d / "src"), x[:96, :96, :96])
        torch.save({"model": InkNet().state_dict()}, d / "test.pt")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("infer.py")),
                str(d / "src"),
                str(d / "test.pt"),
                str(d / "out"),
                "--z",
                "40",
                "58",
                "--um",
                "9.362",
            ],
            check=True,
        )
        y = zarr.open_array(str(d / "out"), mode="r")
        assert (
            y.shape == (18, 96, 96)
            and y.attrs["z_start"] == 40
            and y.attrs["complete"]
            and np.isfinite(y[:]).all()
            and np.std(y[:]) > 0
        )
        print("zarr round trip", y.shape)


if __name__ == "__main__":
    main()
