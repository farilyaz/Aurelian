"""Metadata-only appraisal of official original scans. No array payload access."""

import json, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from xml.etree import ElementTree as ET
from sources import metadata, s3
from infer import starts

IDS = """0125 20250821151825 20261223220532
0191 20250821151635 20261223220531
0211 20250821151803 20261223201402
0257 20250821151750 20261223202814
0268 20251110183117 20261223214137
0358 20250821151737 20261223203033
0800 20250521135224
0813 20250821151723 20261223203449
0826 20250821151701
1203 20250820131727 20261223201356
1218 20250521120456 20261223210333
1447 20250521151220 20261223155235
1545 20250821151648"""


def scan(line):
    name, primary, *alternates = line.split()
    prefix = "PHerc" + name + "/volumes/"
    root = ET.fromstring(
        metadata(
            s3 + "?" + urlencode({"list-type": 2, "prefix": prefix, "delimiter": "/"})
        )
    )
    dirs = [el.text for el in root.findall(".//{*}CommonPrefixes/{*}Prefix")]
    matches = [
        p
        for p in dirs
        if p.startswith(prefix + primary + "-") and p.endswith("masked.zarr/")
    ]
    if len(matches) != 1:
        raise ValueError((primary, matches))
    path = matches[0]
    url = s3 + path + "0/.zarray"
    buf = metadata(url)
    meta = json.loads(buf)
    z, y, x = meta["shape"]
    pitch = float(path.split("/")[-2].split("-")[1].split("um")[0])
    lo = 2 * z // 3
    tiles = sum(i + 96 > lo for i in starts(z)) * len(starts(y)) * len(starts(x))
    return dict(
        scroll="PHerc" + name,
        original=primary,
        other_ids=alternates,
        source=url,
        sha256=hashlib.sha256(buf).hexdigest(),
        um=pitch,
        shape_zyx=[z, y, x],
        dtype=meta["dtype"],
        approx_upper_third_z=[lo, z],
        tiles=tiles,
        output_f32_GiB=round((z - lo) * y * x * 4 / 2**30, 2),
        allow_training=False,
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(scan, IDS.splitlines()))
    print([(r["scroll"], r["um"], r["dtype"], r["tiles"]) for r in rows])
    print(
        "total tiles",
        sum(r["tiles"] for r in rows),
        "GiB",
        sum(r["output_f32_GiB"] for r in rows),
    )
    Path("evaluation.json").write_text(
        json.dumps(
            dict(
                source="https://scrollprize.org/prizes#3d-ink-detection-prize",
                scans=rows,
            ),
            indent=2,
        )
        + "\n"
    )
