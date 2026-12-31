"""Check native mesh candidates against the source volume, metadata only."""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from sources import metadata


def main():
    docs = json.loads(Path("sources.json").read_text())

    def inspect(path):
        meta = json.loads(metadata(docs["s3"] + path + "meta.json"))
        return dict(path=path, scale=meta["scale"], bbox_xyz=meta["bbox"])

    with ThreadPoolExecutor(4) as pool:
        matches = list(
            pool.map(
                inspect, [p for row in docs["entries"] for p in row.get("meshes", [])]
            )
        )
    for m in matches:
        print(m["path"].split("/")[-2], m["scale"][0], round(m["bbox_xyz"][1][2]))
    Path("native.json").write_text(json.dumps(matches, indent=2) + "\n")


if __name__ == "__main__":
    main()
