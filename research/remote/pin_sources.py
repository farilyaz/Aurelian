"""Online inventory: file listings and metadata only. Never request dataset payloads."""

from concurrent.futures import ThreadPoolExecutor
import json, hashlib
from pathlib import Path
from huggingface_hub import list_bucket_tree, get_bucket_paths_info
from sources import hf, bucket, s3, metadata
import paris


def listing(prefix):
    return list(list_bucket_tree(bucket, prefix=prefix, recursive=False, token=False))


def describe(x):
    return {"url": hf + x.path, "bytes": x.size, "xet": x.xet_hash}


def family(path):
    listing_files = listing(path)
    assets = [
        describe(o)
        for o in listing_files
        if o.path.endswith(".tif")
        and any(
            w in o.path for w in ["inklabels", "supervision_mask", "validation_mask"]
        )
        or o.path.endswith(("/meta.json", "/x.tif", "/y.tif", "/z.tif"))
    ]
    return dict(folder=path, assets=assets)


def main():
    roots = ["841", "0009b", "0500p2", "man5"]
    segments = [
        d.path for r in roots for d in listing("ink/" + r) if d.type == "directory"
    ]
    doc = json.loads(Path("sources.json").read_text())
    paths = [
        r[k]
        for r in doc["entries"]
        for k in ("inklabels", "supervision_mask", "validation_mask")
        if r[k]
    ]
    paths.extend(
        [
            "ink_9um/README.md",
            paris.LABEL.removeprefix(hf),
            "ink_paris4_3d_4.8um_gambiarra/README.md",
            "ink_paris4_3d_4.8um_gambiarra/LICENSE",
            "pherc1667-two-faced/README.md",
            "pherc1667-two-faced/pherc1667_two_faced.parquet",
            "pherc1667-two-faced/SHA256SUMS",
        ]
    )
    ids = sorted(
        [describe(x) for x in get_bucket_paths_info(bucket, paths, token=False)],
        key=lambda a: a["url"],
    )
    if len(ids) != len(paths):
        raise ValueError("changed sources")
    urls = [paris.URL + ".zarray", s3 + doc["raw"] + "0/.zarray"] + [
        s3 + r["surface"] + "0/.zarray" for r in doc["entries"] if r["plane"] == 14
    ]

    def check(url):
        return dict(url=url, sha256=hashlib.sha256(metadata(url)).hexdigest())

    with ThreadPoolExecutor(4) as pool:
        other = list(pool.map(family, segments))
        info = list(pool.map(check, urls))
    print([(r["folder"], len(r["assets"])) for r in other])
    Path("source-pins.json").write_text(
        json.dumps(dict(metadata=info, hf_objects=ids, additional=other), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
