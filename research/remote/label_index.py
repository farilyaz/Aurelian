"""Index byte-identical mask chunks from public bucket metadata only."""

import argparse
from collections import defaultdict
from itertools import islice
import json
from pathlib import Path

from huggingface_hub import list_bucket_tree

HERE = Path(__file__).resolve().parent
SEGMENTS = {
    "w035", "w039", "w040", "w041",
    "pherc1667-w023", "pherc1667-w029", "pherc1667-w031",
}


def aliases(prefix):
    tree = list_bucket_tree(
        "scrollprize/datasets", prefix=prefix, recursive=False, token=False
    )
    identical = defaultdict(list)
    for entry in islice(tree, 80000):
        if entry.type != "file" or not entry.xet_hash:
            continue
        key = entry.path.rsplit("/", 1)[-1].split(".")
        if len(key) == 3 and all(i.isdecimal() for i in key):
            identical[entry.xet_hash, entry.size].append(entry.path)
    groups = sorted(identical.values(), key=lambda paths: (-len(paths), paths[0]))
    return {
        path: group[0]
        for group in groups[:32] if len(group) >= 8
        for path in group[1:]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    doc = json.loads((HERE / "sources.json").read_text())
    index = {}
    for entry in doc["entries"]:
        if entry["name"] in SEGMENTS:
            source = entry["validation_mask"] or entry["supervision_mask"]
            index.update(aliases(source.removesuffix(".zarray").rstrip("/")))
    with args.output.open("x") as dst:
        json.dump(index, dst, sort_keys=True, separators=(",", ":"))
    print(f"Indexed {len(index)} repeated mask chunks")


if __name__ == "__main__":
    main()
