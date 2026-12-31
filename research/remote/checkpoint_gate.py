"""Offline gate for a direct Paris4 export, paired trial or CPU smoke."""

import argparse, json, hashlib
from pathlib import Path
import torch, numpy as np
from ink import InkNet
from train_ink import sample
from ready import audit
from stream import run, plan
from infer import predict


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def check(manifest, checkpoint, freeze=None):
    review = audit(manifest)
    run_info = json.loads((checkpoint.parent / "run.json").read_text())
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    kind = weights["mode"]
    if (
        kind not in ("center", "rotate")
        or kind != run_info["mode"]
        or weights["manifest_sha256"] != review["manifest_sha256"]
    ):
        raise ValueError("source or mode mismatch")
    if (
        not 1 <= weights["step"] <= run_info["completed"] == run_info["requested"]
        or not np.isfinite(weights["validation_loss"])
        or weights["validation_loss"] != run_info["best_validation_loss"]
    ):
        raise ValueError("incomplete or inconsistent run")
    code = Path(__file__).resolve().parent
    if freeze:
        lock = json.loads(freeze.read_text())
        ids = lock["identity"]
        j = 1 if kind == "center" else 2
        if (
            lock["split"] != "val"
            or lock["selected"] != kind
            or ids[0] != review["manifest_sha256"]
            or ids[j] != sha(checkpoint)
            or ids[j + 2] != sha(checkpoint.parent / "run.json")
            or ids[5:]
            != [
                sha(code / k)
                for k in (
                    "compare.py",
                    "ink.py",
                    "train_ink.py",
                    "rotations.py",
                    "paris.py",
                )
            ]
        ):
            raise ValueError("different validation choice or code")
    net = InkNet().eval()
    net.load_state_dict(weights["model"], strict=True)
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("nonfinite weights")
    rows = list(map(json.loads, manifest.read_text().splitlines()))
    row = next(r for r in rows if r["split"] == "train")
    x = sample(manifest.parent, row, "cpu")[0][0, 0].numpy()
    ref = np.empty_like(x, dtype="f4")
    predict(net, x, ref, 0, 96)
    out = np.empty_like(ref)
    run(net, x, out, plan(x.shape, [[0, 96]] * 3))
    if not np.array_equal(ref, out) or not np.isfinite(out).all() or np.ptp(out) == 0:
        raise ValueError("failed single-tile parity or constant output")
    return dict(
        purpose="validation selection" if freeze else "mechanical smoke only",
        weights_sha256=sha(checkpoint),
        manifest_sha256=review["manifest_sha256"],
        best_step=weights["step"],
        range_on_one_training_cube=[float(out.min()), float(out.max())],
        warnings=review["warnings"],
        gpu_authorized=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--freeze", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(check(args.manifest, args.checkpoint, args.freeze), indent=2))
