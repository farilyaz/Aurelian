"""Stage paired native-resolution slabs on their published review grid."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError

import numpy as np

from stage_ink_cross_scroll import PARIS_TRAIN, PHERC1667_TEST
from surface_ablation import HttpReader, array, checked_read


class NativeReader(HttpReader):
    def get(self, url, limit=16 * 2**20):
        try:
            return super().get(url, limit)
        except HTTPError:
            raise
        except URLError:
            alternate = url.replace(
                "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/",
                "https://s3.us-east-1.amazonaws.com/vesuvius-challenge-open-data/",
                1,
            )
            if alternate == url:
                raise
            try:
                return super().get(alternate, limit)
            except URLError as error:
                raise URLError(f"{url}: {error.reason}") from error


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("coarse", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=("train", "test"), default="train")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    a = p.parse_args()
    if sys.platform != "linux":
        p.error("this command stages raw CT only on remote Linux")
    source = json.loads((a.coarse / "manifest.json").read_text())
    allowed = PARIS_TRAIN if a.split == "train" else PHERC1667_TEST
    if any(row["segment"] not in allowed or row["split"] != a.split for row in source):
        raise ValueError("input differs from the fixed cohort")
    a.out.mkdir(exist_ok=a.resume)
    partial = a.out / "manifest.partial.json"
    staged = {r["file"]: r for r in json.loads(partial.read_text())} if a.resume and partial.exists() else {}
    rd = NativeReader(1500 * 2**20)

    def fetch(row):
        if Path(row["file"]).name != row["file"]:
            raise ValueError("invalid input tile path")
        saved = staged.get(row["file"])
        if saved is not None:
            if any(saved[k] != v for k, v in row.items()) or not (a.out / row["file"]).is_file():
                raise ValueError("saved staging record differs from source")
            return dict(saved, native_um=row["resolution_um"]/4)
        with np.load(a.coarse / row["file"], allow_pickle=False) as data:
            other, known, ink = (data[k] for k in ("raw", "known", "label"))
        if sha256(other.tobytes()).hexdigest() != row["raw_sha256"]:
            raise ValueError("original training tile mismatch")
        lowres = array(rd, row["surface"])
        root = row["surface"].removesuffix("2/")
        highres = array(rd, root + "0/")
        if highres.shape[0] != 109 or tuple(highres.shape[1:]) != tuple(4 * s for s in lowres.shape[1:]):
            raise ValueError("native comparison requires exact fourfold UV alignment")
        y, x = 4 * row["y"], 4 * row["x"]
        try:
            values = checked_read(highres, (38, y, x), (71, y+512, x+512))[::4]
        except ValueError as error:
            if "missing chunk" in str(error):
                print(row["file"], "excluded, missing native CT", flush=True)
                return None
            raise
        pooled = values.astype(np.float32).reshape(9, 128, 4, 128, 4).mean((2, 4))
        observed = [float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) for a, b in zip(pooled, other)]
        if min(observed) < .95 or not np.isfinite(observed).all():
            print(row["file"], "excluded, native and reference grid mismatch", observed, flush=True)
            return None
        name = row["file"]
        meta = dict(row, native_url=root+"0/", native_origin_yx=[y, x], native_um=row["resolution_um"]/4, native_shape=list(values.shape),
                    native_sha256=sha256(values.tobytes()).hexdigest(), coarse_plane_correlations=observed,
                    label_grid="coarse; one reviewed value per native 4x4 block")
        np.savez_compressed(a.out / name, native=values, raw=other, known=known, label=ink, metadata=json.dumps(meta))
        return meta

    report = []
    with ThreadPoolExecutor(a.workers) as pool:
        for changed in pool.map(fetch, source):
            if changed is not None:
                report.append(changed)
                if len(report) >= len(staged):
                    temp = partial.with_suffix(".tmp")
                    temp.write_text(json.dumps(report, indent=2) + "\n")
                    temp.replace(partial)
                print(changed["file"], len(report), min(changed["coarse_plane_correlations"]), rd.used, flush=True)
    if not report:
        raise ValueError("no native training slabs passed")
    (a.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print("NATIVE_PAIRS_DONE", len(report), rd.used, flush=True)


if __name__ == "__main__":
    main()
