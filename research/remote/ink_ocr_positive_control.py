"""Run the same optical reader on the organizer's complete PHerc1667 map."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from kit.letterread import read
from read_frozen_panels import WEIGHTS, WEIGHTS_HASH, reduce
from surface_ablation import DOC, ENTRIES, HttpReader


def map_url(w):
    prefix = ENTRIES["pherc1667-" + w]["group"] + "/ink-detection/downsampled/"
    query = urlencode({"list-type": "2", "prefix": prefix, "max-keys": 80})
    with urlopen(DOC["s3"] + "?" + query, timeout=20) as response:
        root = ET.fromstring(response.read(1 << 20))
    keys = [e.text for e in root.findall(".//{*}Key")]
    matches = [k for k in keys if "2.399um" in k and "new_canon_autoresearch_recipe" in k
               and "-t2-" not in k and k.endswith("stride128-ds8.jpg")]
    if len(matches) != 1:
        raise ValueError(f"need exactly one canonical map for {w}")
    return DOC["s3"] + matches[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--windings", nargs="+", choices=("w013", "w023"), default=("w013", "w023"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    reader = HttpReader(32*2**20)
    for w in a.windings:
        url = map_url(w)
        raw = reader.get(url, limit=8*2**20)
        with Image.open(BytesIO(raw)) as image:
            gray = np.asarray(image.convert("L"), dtype=np.uint8)
        h, width = (n // 2 * 2 for n in gray.shape)
        work = reduce(gray[:h, :width].astype(np.float32)) / 255
        answer = read(work, WEIGHTS, letter_px=86, polarity="bright", orientation=True, nulls=6, seed=601,
                      scale_search=False, letter_px_fallback=False)
        if answer["weights"]["sha256"] != WEIGHTS_HASH:
            raise ValueError("unexpected optical weights")
        answer["source"] = dict(segment=w, url=url, jpg_sha256=sha256(raw).hexdigest(), spacing_um=38.384,
                               map_grid="published 8x JPEG averaged by two in both axes")
        (a.out / (w + ".json")).write_text(json.dumps(answer, indent=2, ensure_ascii=False) + "\n")
        c = answer["control"]
        print(w, c.get("status"), c.get("letters_kept"), c.get("null_letters_kept"), flush=True)
    print("POSITIVE_CONTROL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
