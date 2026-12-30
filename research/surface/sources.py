"""Inventory data using only small public metadata responses."""

import hashlib, json, re
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import get_bucket_paths_info

bucket = "scrollprize/datasets"
hf = "https://huggingface.co/buckets/" + bucket + "/resolve/"
s3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
raw = "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/"


def metadata(url):
    assert url.endswith(
        ("README.md", ".zattrs", ".zarray", "meta.json")
    ) or url.startswith(s3 + "?list-type=2")
    with urlopen(url, timeout=20) as r:
        data = r.read(131073)
        if len(data) > 131072:
            raise ValueError(url)
        return data


def native(row):
    prefix = row["surface"].split("surface-volumes/")[0] + "mesh/"
    root = ET.fromstring(
        metadata(
            s3 + "?" + urlencode({"list-type": 2, "prefix": prefix, "max-keys": 300})
        )
    )
    keys = {k.text for k in root.findall(".//{*}Key")}
    row["meshes"] = [
        k[:-9]
        for k in sorted(keys)
        if "20250728140407" in k
        and k.endswith("/meta.json")
        and all(k[:-9] + a + ".tif" in keys for a in "xyz")
    ]
    for field in ("inklabels", "supervision_mask"):
        row[field + "_shape"] = json.loads(metadata(hf + row[field]))["shape"]
    assert row["inklabels_shape"] == row["supervision_mask_shape"]
    assert row["inklabels_shape"][0] == 28


def main():
    card = metadata(hf + "ink_9um/README.md")
    rows = []
    for name, surface in re.findall(
        r"^\| (\S+) \| .*?index.html#([^)]*)\)", card.decode(), re.M
    ):
        mode = "native9" if name.startswith("w") else "aligned"
        base = f"ink_9um/labels/{mode}-scrollprizeorg-21slices/{name}/{name}_"
        rows.append(
            dict(
                name=name,
                surface=surface,
                plane=14 if mode == "native9" else 10,
                group=surface.split("/surface-volumes")[0],
                **{
                    k: base + k + ".zarr/0/.zarray"
                    for k in ("inklabels", "supervision_mask", "validation_mask")
                },
            )
        )
    assert len(rows) == 29
    paths = [
        r[k] for r in rows for k in ("inklabels", "supervision_mask", "validation_mask")
    ]
    seen = {o.path for o in get_bucket_paths_info(bucket, paths, token=False)}
    for r in rows:
        for field in ("inklabels", "supervision_mask"):
            assert r[field] in seen, r[field]
        if r["validation_mask"] not in seen:
            r["validation_mask"] = None
    rawmeta = json.loads(metadata(s3 + raw + "0/.zarray"))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(native, [r for r in rows if r["plane"] == 14]))
    Path("sources.json").write_text(
        json.dumps(
            dict(
                source=hf + "ink_9um/README.md",
                sha256=hashlib.sha256(card).hexdigest(),
                s3=s3,
                raw=raw,
                metadata=rawmeta,
                entries=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        len(rows),
        len({r["group"] for r in rows}),
        len(seen),
        [(r["name"], len(r["meshes"])) for r in rows if "meshes" in r],
    )


if __name__ == "__main__":
    main()
