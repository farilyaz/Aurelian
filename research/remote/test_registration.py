"""Independent synthetic geometry, Zarr missing-data, ambiguity and export checks."""

import numpy as np
from register import calibrate, checked_read, locate
from prepare import crop
from scipy.ndimage import map_coordinates
import zarr


def main():
    rng = np.random.default_rng(253)
    raw = rng.integers(0, 256, (120, 144, 144), dtype="u1")
    r, c = np.indices((16, 16))
    mesh = np.stack((c * 8 + 5, r * 8 + 5, np.full_like(r, 60)), axis=-1).astype(float)
    # Independent planar render without calling locate or sample.
    k, y, x = np.indices((28, 128, 128))
    wrong = mesh + [4, 1, 0]
    for sign, center in ((-1, 13.5), (1, 14)):
        surf = map_coordinates(
            raw.astype("f4"),
            [60 + sign * (k - center), y + 5.5, x + 5.5],
            order=1,
            prefilter=False,
        )
        reg = calibrate(raw, surf, {"correct": mesh, "shifted": wrong})
        assert (
            reg["passed"]
            and reg["mesh"] == "correct"
            and reg["sign"] == sign
            and reg["center"] == center
        ), reg["verification"]
        print(sign, center, reg["verification"])
    assert not calibrate(raw, surf, {"a": mesh, "b": mesh})["passed"]
    assert not calibrate(raw, surf, {"a": wrong, "b": wrong + 2})["passed"]
    labels = np.zeros_like(surf, dtype="u1")
    mask = np.zeros_like(labels)
    mask[14, 55:67, 55:67] = 255
    labels[14, 55:58, 55:58] = 1
    allow = np.zeros((128, 128), "u1")
    allow[55:65, 55:65] = 1
    from propose import choose

    prior = []
    assert len(choose(mesh, mask, allow, reg, prior, "train", 2)) == 1
    try:
        choose(mesh, mask, allow, reg, prior, "val", 2)
    except ValueError:
        pass
    else:
        raise AssertionError("overlapping validation proposal")
    origin, data = crop(raw, mesh, labels, mask, allow, [60, 60], reg)
    assert origin == [12, 18, 18] and np.array_equal(
        data["raw"], raw[12:108, 18:114, 18:114]
    )
    assert len(data["bags"]) > 0 and len(data["blank"]) > 0
    assert not np.intersect1d(data["bags"], data["blank"]).size
    assert not locate(mesh, [[1, 1]], (128, 128))[2][0]
    missing = zarr.zeros((28, 128, 128), chunks=(28, 64, 64), dtype="u1")
    try:
        checked_read(missing, [14, 0, 0], [15, 1, 1])
    except ValueError:
        pass
    else:
        raise AssertionError("missing chunk accepted")
    missing[14, 0, 0] = 1
    assert checked_read(missing, [14, 0, 0], [15, 1, 1]).item() == 1
    print("ambiguity, wrong mapping, crop, mask and sparse store tests passed")


if __name__ == "__main__":
    main()
