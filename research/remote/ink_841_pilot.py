"""Bounded native-grid PHerc0841 pilot with conservative review-mask reduction."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.error import HTTPError

import joblib
import numpy as np
import torch

from ink_cross_scroll import SlabNet, forward
from ink_reflect_train import candidate_factory
from ink_multisource import summarize
from surface_ablation import HttpReader, array, checked_read, features
from transfer_native_http import HttpStore
import zarr

ROOT = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink/841/w00/"


class SparseInkStore(HttpStore):
    def __getitem__(self, key):
        try:
            return self.reader.get(self.root + key)
        except HTTPError as error:
            if error.code == 404:
                raise KeyError(key) from error
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "incumbent", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--origin-coarse-yx", type=int, nargs=2, help="inspect one previously verified mask location")
    p.add_argument("--mask", choices=("validation", "supervision"), default="validation")
    p.add_argument("--protocol", type=Path, help="frozen prospective sampling and model specification")
    p.add_argument("--resume", action="store_true", help="resume a protocol run after a transport failure")
    a = p.parse_args()
    protocol = json.loads(a.protocol.read_text()) if a.protocol else None
    seed, limit, count = (protocol["seed"], protocol["max_candidate_cells"], protocol["max_accepted_crops"]) if protocol else (9241, 96, 3)
    excluded = list(protocol["excluded_native_origins_yx"]) if protocol else []
    margin = protocol["exclusion_margin_native_pixels"] if protocol else 0
    if protocol:
        a.mask = protocol["mask"]
        if a.origin_coarse_yx or limit > 192 or count > 6 or protocol["transfer_cap_mib"] != 256:
            p.error("unsupported prospective protocol")
    if sys.platform != "linux":
        p.error("raw CT preparation runs on the remote Linux host")
    if a.resume and not protocol:
        p.error("resume requires a frozen protocol")
    a.out.mkdir(exist_ok=a.resume)
    if (a.out / "report.json").exists():
        raise ValueError("completed pilot already exists")
    f = json.loads((a.candidate / "frozen.json").read_text())
    if protocol and f["checkpoint_sha256"] != protocol["candidate_sha256"]:
        raise ValueError("candidate differs from prospective protocol")
    if any("841" in r["segment"] for r in f["train"] + f["validation"]):
        raise ValueError("candidate has seen this scroll")
    if sha256((a.candidate / "reflect.pt").read_bytes()).hexdigest() != f["checkpoint_sha256"]:
        raise ValueError("candidate checkpoint mismatch")
    model = candidate_factory(f)(1).eval()
    model.load_state_dict(torch.load(a.candidate / "reflect.pt", weights_only=True)["model"])
    old = json.loads((a.incumbent / "frozen.json").read_text())
    if protocol and old["hashes"]["texture.joblib"] != protocol["texture_sha256"]:
        raise ValueError("texture differs from prospective protocol")
    for name in ("center_cnn.pt", "texture.joblib"):
        if sha256((a.incumbent / name).read_bytes()).hexdigest() != old["hashes"][name]:
            raise ValueError("comparator digest mismatch")
    center = SlabNet(1).eval()
    center.load_state_dict(torch.load(a.incumbent / "center_cnn.pt", weights_only=True)["model"])
    texture = joblib.load(a.incumbent / "texture.joblib")
    torch.set_num_threads(2)
    rd = HttpReader((128 if a.resume else 256) * 2**20)
    mask_name = f"w00_{a.mask}_mask_v2.zarr"
    ct, mask = [array(rd, ROOT + path + "/0/") for path in ("w00.zarr", mask_name)]
    ink = zarr.open_array(SparseInkStore(rd, ROOT + "w00_inklabels_v2.zarr/0/"), mode="r")
    if ink.fill_value != 0 or ink.dtype != np.uint8:
        raise ValueError("unexpected sparse ink representation")
    coarse = array(rd, ROOT + mask_name + "/2/")
    if ct.shape != mask.shape or mask.shape != ink.shape or ct.shape[0] != 65:
        raise ValueError("native grid mismatch")
    cells = np.array(list(np.ndindex(coarse.shape[1] // 128, coarse.shape[2] // 128))) * 128
    cells = cells[np.random.default_rng(seed).permutation(len(cells))]
    if a.origin_coarse_yx is not None:
        cells = np.array([a.origin_coarse_yx])
    records, groups = [], []
    start = 0
    if a.resume:
        previous_index = -1
        for path in sorted(a.out.glob("tile-*.npz")):
            with np.load(path, allow_pickle=False) as data:
                m = json.loads(str(data["metadata"]))
                yy, xx = m["origin_native_yx"]
                index = np.flatnonzero((cells[:, 0] == yy//4) & (cells[:, 1] == xx//4))
                if len(index) != 1 or not previous_index < index[0] < limit:
                    raise ValueError("saved crop order differs from protocol")
                previous_index = int(index[0])
                if not np.allclose(forward(model, data["raw"], False), data["context"], atol=1e-7, rtol=0):
                    raise ValueError("saved crop prediction differs")
                keep, label = data["known"], data["label"]
                groups.append((label[keep], {k:data[k][keep] for k in ("context", "original", "texture", "uniform")}))
            records.append(m)
            excluded.append([yy, xx])
        if not records:
            raise ValueError("resume has no saved crops")
        start = previous_index + 1
        print("841_RESUMED", len(records), "next cell", start, flush=True)
    for y, x in cells[start:limit]:
        yy, xx = int(y)*4, int(x)*4
        if any(abs(yy-py) < 512+2*margin and abs(xx-px) < 512+2*margin for py,px in excluded):
            continue
        try:
            hint = checked_read(coarse, (32, y, x), (33, y+128, x+128))[0] > 0
            if hint.sum() < 96:
                print("841_SKIP_COARSE", int(y), int(x), int(hint.sum()), flush=True)
                continue
            lo, hi = (32, yy, xx), (33, yy+512, xx+512)
            reviewed = checked_read(mask, lo, hi)[0] > 0
            truth = np.asarray(ink[32:33, yy:yy+512, xx:xx+512])[0] > 0
            blocks = truth.reshape(128, 4, 128, 4)
            all_ink, any_ink = blocks.all((1, 3)), blocks.any((1, 3))
            keep = reviewed.reshape(128, 4, 128, 4).all((1, 3)) & (all_ink == any_ink)
            if keep.sum() < 96:
                print("841_SKIP_NATIVE", int(y), int(x), int(reviewed.sum()), int(keep.sum()), flush=True)
                continue
            native = checked_read(ct, lo, hi)[0]
        except ValueError as error:
            if "missing chunk" not in str(error):
                raise
            print("841_SKIP_MISSING", int(y), int(x), str(error), flush=True)
            continue
        raw = np.repeat(native.reshape(128, 4, 128, 4).mean((1, 3))[None], 9, axis=0)
        if raw.std() < 1:
            continue
        field = features(raw)[0]
        pred = dict(context=forward(model, raw, False), original=forward(center, raw, False),
                    texture=texture.predict_proba(field.reshape(-1, field.shape[-1]))[:, 1].reshape(keep.shape),
                    uniform=np.full(keep.shape, .5))
        groups.append((all_ink[keep], {k: v[keep] for k, v in pred.items()}))
        m = dict(origin_native_yx=[yy, xx], native_shape=[512, 512], depth_index=32,
                 ink=int(all_ink[keep].sum()), blank=int((~all_ink[keep]).sum()),
                 native_sha256=sha256(native.tobytes()).hexdigest(),
                 per_crop=summarize([groups[-1]]))
        records.append(m)
        if protocol:
            excluded.append([yy, xx])
        np.savez_compressed(a.out / f"tile-{len(records):02}.npz", raw=raw, known=keep, label=all_ink,
                            **pred, metadata=json.dumps(m))
        print("841_NATIVE_TILE", m, rd.used, flush=True)
        if len(records) == count:
            break
    result = dict(source=ROOT, ct_shape=list(ct.shape), coarse_mask_shape=list(coarse.shape),
        mask_source=ROOT + mask_name, mask_role=a.mask,
        sampling=dict(seed=seed, max_candidate_cells=limit, max_accepted_crops=count),
        protocol_sha256=sha256(a.protocol.read_bytes()).hexdigest() if a.protocol else None,
        transport_resume=a.resume,
        current_attempt_cap_mib=128 if a.resume else 256,
        cumulative_transfer_bound_mib=384 if a.resume else 256,
        transport_note="connection reset; resumed after last saved accepted crop; prior attempt byte count unavailable" if a.resume else None,
        forced_origin_coarse_yx=a.origin_coarse_yx,
        reduction="native center plane 32, mean 4x4 CT; all 16 pixels reviewed and agreeing label",
        ink_fill_policy="404 chunks use declared Zarr zero fill inside explicitly reviewed mask; other HTTP failures raise",
        candidate_sha256=f["checkpoint_sha256"], tiles=records, bytes=rd.used,
        metrics=summarize(groups) if groups else None,
        limitation="pilot alignment follows packaged native array coordinates; physical spacing and scan-reference discrepancy unresolved")
    (a.out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print("841_PILOT_COMPLETE", result["metrics"], flush=True)


if __name__ == "__main__":
    main()
