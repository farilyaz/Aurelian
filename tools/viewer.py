"""Assemble an offline reviewer with only local CT crops and projected mesh edges."""

import base64, io, json, argparse
from pathlib import Path
import numpy as np
from PIL import Image


def frame(ct, x, mask, center, lo, hi):
    buf = io.BytesIO()
    Image.fromarray(
        np.clip((ct.astype(float) - lo) * 255 / max(hi - lo, 1), 0, 255).astype("u1")
    ).save(buf, "PNG")
    hits = []
    for a in (0, 1):
        grid = (x - center).swapaxes(0, a)
        m = mask.swapaxes(0, a)
        u, v = grid[:-1], grid[1:]
        sel = ((u[..., 0] <= 0) & (v[..., 0] > 0)) | (
            (u[..., 0] > 0) & (v[..., 0] <= 0)
        )
        flag = (m[:-1] | m[1:])[sel]
        u, v = u[sel], v[sel]
        pts = u - (v - u) * (u[:, 0:1] / (v[:, 0:1] - u[:, 0:1]))
        for (_, y, w), bad in zip(pts, flag):
            if abs(w) < 192 and abs(y) < 128:
                hits.append([round(w + 192, 2), round(y + 128, 2), bool(bad)])
    return [base64.b64encode(buf.getvalue()).decode(), hits]


def build(mesh, preview, stack, output):
    x = np.load(mesh)["X"]
    z = np.load(preview / "review.npz")
    m = z["marks"]
    initial = json.loads((preview / "review.json").read_text()).get("initial", False)
    if m.shape != x.shape[:2]:
        raise ValueError("Preview and mesh shapes differ")
    votes = {f"{i},{j}": int(m[i, j]) for i, j in np.argwhere(m)}
    regions = []
    for path in sorted(stack.glob("*.npz")):
        a = np.load(path)
        p = tuple(a["cell"])
        center = a["center"]
        if not np.array_equal(np.rint(x[p]), center) or (
            not initial and not z["reject"][p]
        ):
            raise ValueError("Stack does not match the supplied mesh and preview")
        lo, hi = np.percentile(a["ct"], [1, 99])
        frames = [
            frame(ct, x, z["reject"], center + [offset, 0, 0], lo, hi)
            for ct, offset in zip(a["ct"], a["offsets"])
        ]
        regions.append(
            dict(
                cell=list(map(int, p)),
                center=center.tolist(),
                offsets=a["offsets"].tolist(),
                frames=frames,
            )
        )
    if not regions:
        raise ValueError("No section stacks")
    data = json.dumps(
        dict(regions=regions, votes=votes, initial=initial), allow_nan=False
    )
    output.write_text(
        Path(__file__)
        .with_name("viewer.template.html")
        .read_text()
        .replace("/*DATA*/", data)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["mesh", "preview", "stack", "output"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    build(a.mesh, a.preview, a.stack, a.output)
