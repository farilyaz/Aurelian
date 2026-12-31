"""Synthetic files live only in a temporary directory."""

import json, hashlib, tempfile
from pathlib import Path
import numpy as np
import torch
from train_ink import validate, run


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        rng = np.random.default_rng(5)
        rows = []
        for i, segment in enumerate(["w035", "w039"]):
            file = base / f"{segment}.npz"
            np.savez(
                file,
                raw=rng.integers(0, 256, (96, 96, 96), dtype="u1"),
                bags=np.array([[100, 101, 102]]),
                blank=np.array([201, 202]),
            )
            rows.append(
                dict(
                    volume="20250728140407",
                    segment=segment,
                    registration_checked=True,
                    bag_layout="center-first",
                    origin_zyx=[3000 + i * 220, 3000, 3000],
                    split=["train", "val"][i],
                    file=file.name,
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                )
            )
        for edit in [
            dict(segment="w035"),
            dict(origin_zyx=[3001, 3001, 3001]),
            dict(volume="unknown"),
            dict(origin_zyx=[3120, 3000, 3000]),
            dict(registration_checked=False),
            dict(origin_zyx=[-1, 1, 1]),
        ]:
            try:
                validate([rows[0], rows[1] | edit])
            except ValueError:
                continue
            raise AssertionError(edit)
        m = base / "manifest.jsonl"
        m.write_text("\n".join(map(json.dumps, rows)))
        run(m, base / "out", 1, 2, "cpu")
        assert (
            torch.load(base / "out/best.pt", map_location="cpu", weights_only=True)[
                "step"
            ]
            == 1
        )
        from compare import compare

        run(m, base / "center", 1, 2, "cpu", "center")
        stats = compare(m, base / "center/best.pt", base / "out/best.pt")
        assert stats["segments"]["w039"]["slab"]["n"] == 3
        assert stats["segments"]["w039"]["center"]["ink"] == 1
        print("paired scoring passed")
        print("CPU checkpoint and six rejection checks passed")


if __name__ == "__main__":
    main()
