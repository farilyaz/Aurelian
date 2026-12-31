"""Check native render metadata against labels, without fetching any pixels."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
from sources import metadata


def verify(doc, r):
    path = doc["s3"] + r["surface"]
    a = json.loads(metadata(path + "0/.zarray"))
    attr = json.loads(metadata(path + ".zattrs"))
    if (
        a["shape"] != r["inklabels_shape"]
        or a["shape"] != r["supervision_mask_shape"]
        or a["shape"][0] != 28
    ):
        raise ValueError(r["name"])
    if (
        attr.get("canvas_size") != a["shape"][:0:-1]
        or attr.get("slice_step") != 1
        or attr.get("source_group") != 0
    ):
        raise ValueError(attr.keys())
    return dict(
        segment=r["name"],
        shape=a["shape"],
        canvas=attr["canvas_size"],
        axis=attr["note_axes_order"],
        step=attr["slice_step"],
        scale=attr["multiscales"][0]["datasets"][0]["coordinateTransformations"][0][
            "scale"
        ],
    )


if __name__ == "__main__":
    doc = json.loads(Path("sources.json").read_text())
    with ThreadPoolExecutor(4) as pool:
        rows = list(
            pool.map(
                lambda r: verify(doc, r),
                [r for r in doc["entries"] if r["plane"] == 14],
            )
        )
    print(rows)
    Path("renders.json").write_text(json.dumps(rows, indent=2) + "\n")
