"""Apply one fixed Paris4 validation choice to independently reviewed PHerc0139 centers."""

import argparse, json
from pathlib import Path
import torch, numpy as np
from sklearn.metrics import average_precision_score
from train_ink import InkNet, sample, validate
from resume import digest
from register import NATIVE
import paris


def summarize(blocks, cut):
    y, score, intensity = np.concatenate(blocks, axis=1)
    weights = np.concatenate([np.full(q.shape[1], 1 / q.shape[1]) for q in blocks])
    result = dict(
        crops=len(blocks),
        ink=int(y.sum()),
        blanks=int((1 - y).sum()),
        prevalence=float(y.mean()),
    )
    if y.any():
        result["recall"] = float((score[y == 1] >= cut).mean())
    if (y == 0).any():
        result["fpr"] = float((score[y == 0] >= cut).mean())
    if len(np.unique(y)) == 2:
        result.update(
            ap=float(average_precision_score(y, score)),
            crop_balanced_ap=float(
                average_precision_score(y, score, sample_weight=weights)
            ),
            intensity_ap=float(average_precision_score(y, intensity)),
        )
    return result


@torch.inference_mode()
def evaluate(source, lock, checkpoint, target, device="cpu"):
    saved = json.loads(lock.read_text())
    choice = saved["selected"]
    if saved["split"] != "val" or choice not in ("center", "rotate"):
        raise ValueError("need Paris4 validation lock")
    if (
        digest(source.read_bytes()) != saved["identity"][0]
        or digest(checkpoint.read_bytes())
        != saved["identity"][1 if choice == "center" else 2]
    ):
        raise ValueError("source or checkpoint changed")
    if digest(Path(__file__).with_name("ink.py").read_bytes()) != saved["identity"][6]:
        raise ValueError("model implementation changed")
    training = list(map(json.loads, source.read_text().splitlines()))
    validate(training)
    if any(r["volume"] != paris.VOL or r["pool"] != 2 for r in training):
        raise ValueError("need pooled 9.6 um training")
    rows = list(map(json.loads, target.read_text().splitlines()))
    validate(rows, require_train=False)
    d = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if d["manifest_sha256"] != saved["identity"][0] or d["mode"] != choice:
        raise ValueError("wrong checkpoint")
    model = InkNet()
    model.load_state_dict(d["model"])
    model.to(device).eval()
    cut = saved["cuts"][choice]
    if not 0 <= cut <= 1:
        raise ValueError("invalid threshold")
    groups = {}
    for row in rows:
        seg = row["segment"]
        if (
            row["volume"] != "20250728140407"
            or seg not in NATIVE
            or row["bag_layout"] != "center-first"
        ):
            raise ValueError("expected native PHerc0139")
        report = target.parent / (seg + ".json")
        if row["registration_sha256"] != digest(report.read_bytes()):
            raise ValueError("registration changed")
        reg = json.loads(report.read_text())
        if (
            not reg["passed"]
            or reg["mesh"] != row["mesh"]
            or reg["mesh"] not in NATIVE[seg]["meshes"]
        ):
            raise ValueError("unverified transform")
        x, p, n = sample(target.parent, row, device)
        centers = p[:, 0].unique()
        idx = torch.cat((centers, n))
        scores = model(x).flatten()[idx].sigmoid().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite")
        y = (np.arange(len(idx)) < len(centers)).astype(float)
        groups.setdefault(seg, []).append(
            np.stack((y, scores, x.flatten()[idx].cpu().numpy()))
        )
    return dict(
        source_sha256=saved["identity"][0],
        target_sha256=digest(target.read_bytes()),
        checkpoint_sha256=digest(checkpoint.read_bytes()),
        choice=choice,
        cut=cut,
        segments={k: summarize(v, cut) for k, v in groups.items()},
        pooled=summarize(sum(groups.values(), []), cut),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("source", "lock", "checkpoint", "target"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = cli.parse_args()
    torch.set_num_threads(2)
    print(
        json.dumps(
            evaluate(a.source, a.lock, a.checkpoint, a.target, a.device),
            indent=2,
            allow_nan=False,
        )
    )
