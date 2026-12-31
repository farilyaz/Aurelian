"""Compare native center and supplied max-projection inputs with fixed models."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import torch

from ink_841_pilot import ROOT
from ink_cross_scroll import forward
from ink_reflect_train import candidate_factory
from ink_multisource import summarize
from surface_ablation import HttpReader, array, checked_read, features


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("incumbent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pilots", nargs="+", type=Path, required=True)
    a = p.parse_args()
    if sys.platform != "linux":
        p.error("read projection data on the remote Linux host")
    a.out.mkdir(exist_ok=False)
    frozen = json.loads((a.candidate / "frozen.json").read_text())
    checkpoint = a.candidate / "reflect.pt"
    if sha256(checkpoint.read_bytes()).hexdigest() != frozen["checkpoint_sha256"] or frozen.get("depth"):
        raise ValueError("unexpected center-plane candidate")
    model = candidate_factory(frozen)(1).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
    prior = json.loads((a.incumbent / "frozen.json").read_text())
    texture_file = a.incumbent / "texture.joblib"
    if sha256(texture_file.read_bytes()).hexdigest() != prior["hashes"]["texture.joblib"]:
        raise ValueError("texture digest differs")
    texture = joblib.load(texture_file)
    torch.set_num_threads(2)
    rd = HttpReader(32 * 2**20)
    projection = array(rd, ROOT+"w00_max_22_42.zarr/0/")
    groups, records = defaultdict(list), []
    for folder in a.pilots:
        source = json.loads((folder/"report.json").read_text())
        if source["candidate_sha256"] != frozen["checkpoint_sha256"]:
            raise ValueError("saved cohort used different candidate")
        for path, meta in zip(sorted(folder.glob("tile-*.npz")), source["tiles"], strict=True):
            with np.load(path, allow_pickle=False) as data:
                raw, known, label = (data[k] for k in ("raw", "known", "label"))
                original = forward(model, raw, False)
                if not np.allclose(original, data["context"], atol=1e-7, rtol=0):
                    raise ValueError("saved prediction parity failed")
            y,x = meta["origin_native_yx"]
            native_max = checked_read(projection, (32,y,x), (33,y+512,x+512))[0]
            pooled = native_max.reshape(128,4,128,4).mean((1,3))
            projected = np.repeat(pooled[None], 9, axis=0)
            maps = dict(context_center=original, context_projection=forward(model, projected, False),
                        intensity_center=raw[4]/255, intensity_projection=pooled/255,
                        uniform=np.full(known.shape, .5))
            for name, values in (("texture_center",raw), ("texture_projection",projected)):
                field = features(values)[0]
                maps[name] = texture.predict_proba(field.reshape(-1,field.shape[-1]))[:,1].reshape(known.shape)
            score = (label[known], {k:v[known] for k,v in maps.items()})
            groups[folder.name].append(score)
            records.append(dict(cohort=folder.name, native_origin_yx=[y,x],
                saved_tile_sha256=sha256(path.read_bytes()).hexdigest(),
                native_projection_sha256=sha256(native_max.tobytes()).hexdigest(),
                result=summarize([score])))
    report = dict(candidate_sha256=frozen["checkpoint_sha256"], texture_sha256=prior["hashes"]["texture.joblib"],
                  projection_source=ROOT+"w00_max_22_42.zarr/0/",
                  per_cohort={k:summarize(v) for k,v in groups.items()}, per_tile=records, bytes=rd.used,
                  design="fixed center-trained detectors, native depth-max before lateral 4x4 averaging, same labels and crop weights",
                  limitation="post-hoc representation experiment on previously examined regions")
    (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("PROJECTION_INPUT_COMPLETE", {k:v["metrics"] for k,v in report["per_cohort"].items()},flush=True)


if __name__ == "__main__":
    main()
