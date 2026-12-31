"""Measure subpixel texture on the original annotation grid on a CPU."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.nn import functional as F

from ink_cross_scroll import SlabNet, forward, image
from ink_multisource import summarize
from stage_ink_cross_scroll import PARIS_TRAIN, PHERC1667_TEST
from surface_ablation import features

SEED = 4103
STEPS = 480
ARMS = ("coarse", "native_detail")


def detail_fields(center):
    blocks = center.astype(np.float32).reshape(128, 4, 128, 4)
    spread = blocks.std((1, 3))
    dx = np.abs(np.diff(blocks, axis=3)).mean((1, 3))
    dy = np.abs(np.diff(blocks, axis=1)).mean((1, 3))
    return np.stack((spread, (dx + dy) / 2))


def cohort(directory, allowed, manifest_name="manifest.json"):
    batch = []
    seen = set()
    manifest = json.loads((directory / manifest_name).read_text())
    for m in manifest:
        key = (m["segment"], m["y"], m["x"])
        if key[0] not in allowed or key in seen or Path(m["file"]).name != m["file"]:
            raise ValueError(f"unexpected tile {key}")
        seen.add(key)
        with np.load(directory / m["file"], allow_pickle=False) as a:
            raw, native, known, label = [a[k] for k in ("raw", "native", "known", "label")]
        for array, shape, hash_key in (
            (raw, (9, 128, 128), "raw_sha256"), (native, (9, 512, 512), "native_sha256")
        ):
            if array.dtype != np.uint8 or array.shape != shape or sha256(array.tobytes()).hexdigest() != m[hash_key]:
                raise ValueError(f"unexpected CT array for {key}")
        if known.shape != (128, 128) or label.shape != known.shape or not known.any():
            raise ValueError(f"unexpected mask for {key}")
        fields = detail_fields(native[4])
        scale = np.maximum(np.percentile(fields, 90, axis=(1, 2)), 1)
        detail = torch.from_numpy((fields / scale[:, None, None]).astype(np.float32))[None]
        base = image(raw, False)
        batch.append((base, detail, known, label, raw, m))
    if not batch:
        raise ValueError("empty cohort")
    return batch


def inputs(base, detail, arm):
    return torch.cat((base, detail if arm != "coarse" else torch.zeros_like(detail)), dim=1)


@torch.inference_mode()
def predict(net, base, detail, arm):
    return net(inputs(base, detail, arm))[0].sigmoid().numpy()


def train(training, validation, arm, out):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = SlabNet(3)
    opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=.01)
    best = -1.0
    log = []
    for step in range(1, STEPS + 1):
        base, detail, known, label, _, _ = training[rng.integers(len(training))]
        x = inputs(base, detail, arm)
        ink, blank = torch.from_numpy(known & label), torch.from_numpy(known & ~label)
        for axis in (0, 1):
            if rng.integers(2):
                x, ink, blank = x.flip(axis + 2), ink.flip(axis), blank.flip(axis)
        net.train()
        p = net(x)[0]
        loss = .5 * (F.softplus(-p[ink]).sum() / max(int(ink.sum()), 1)
                     + F.softplus(p[blank]).sum() / max(int(blank.sum()), 1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 80 == 0:
            net.eval()
            scores = [(label[known], {arm: predict(net, base, detail, arm)[known]})
                      for base, detail, known, label, _, _ in validation]
            ap = summarize(scores)["metrics"][arm]["balanced_ap"]
            log.append(dict(step=step, ap=ap))
            print(arm, step, ap, flush=True)
            if ap > best:
                best = ap
                torch.save(net.state_dict(), out)
    return log


def freeze(a):
    pairs = cohort(a.pairs, PARIS_TRAIN)
    if {r[-1]["segment"] for r in pairs} != set(PARIS_TRAIN):
        raise ValueError("Paris4 cohort incomplete")
    training = [r for r in pairs if r[-1]["segment"] != "phercparis4-w06"]
    validation = [r for r in pairs if r[-1]["segment"] == "phercparis4-w06"]
    a.out.mkdir(exist_ok=False)
    log = {arm: train(training, validation, arm, a.out / f"{arm}.pt") for arm in ARMS}
    record = dict(train=[r[-1] for r in training], validation=[r[-1] for r in validation],
                  seed=SEED, log=log, checkpoints={arm: sha256((a.out / f"{arm}.pt").read_bytes()).hexdigest() for arm in ARMS})
    (a.out / "frozen.json").write_text(json.dumps(record, indent=2) + "\n")
    print("NATIVE_DETAIL_FROZEN", flush=True)


def evaluate(a):
    record = json.loads((a.out / "frozen.json").read_text())
    if any(r["segment"] not in PARIS_TRAIN for r in record["train"] + record["validation"]):
        raise ValueError("evaluation scroll appeared before freeze")
    incumbent = json.loads((a.incumbent / "frozen.json").read_text())
    for name in ("center_cnn.pt", "texture.joblib"):
        if sha256((a.incumbent / name).read_bytes()).hexdigest() != incumbent["hashes"][name]:
            raise ValueError(f"incumbent digest differs for {name}")
    texture = joblib.load(a.incumbent / "texture.joblib")
    center = SlabNet(1).eval()
    center.load_state_dict(torch.load(a.incumbent / "center_cnn.pt", weights_only=True)["model"])
    nets = {}
    for arm in ARMS:
        path = a.out / f"{arm}.pt"
        if sha256(path.read_bytes()).hexdigest() != record["checkpoints"][arm]:
            raise ValueError(f"checkpoint digest differs for {arm}")
        nets[arm] = SlabNet(3).eval()
        nets[arm].load_state_dict(torch.load(path, weights_only=True))
    scores = defaultdict(list)
    manifest = "manifest.partial.json" if a.partial else "manifest.json"
    pairs = cohort(a.pairs, PHERC1667_TEST, manifest)
    rng = np.random.default_rng(SEED + 1)
    for base, detail, known, label, raw, m in pairs:
        field, _ = features(np.repeat(raw[4:5], 9, axis=0))
        pred = {arm: predict(nets[arm], base, detail, arm)[known] for arm in ARMS}
        shuffled = detail.flatten(2)[:, :, rng.permutation(128**2)].reshape(detail.shape)
        pred["detail_sham"] = predict(nets["native_detail"], base, shuffled, "native_detail")[known]
        pred["center_cnn"] = forward(center, raw, False)[known]
        pred["matched_texture"] = texture.predict_proba(field[known])[:, 1]
        scores[m["segment"]].append((label[known], pred))
    per_winding = {k: summarize(v) for k, v in scores.items()}
    metrics = [r["metrics"] for r in per_winding.values() if r["metrics"]]
    if not metrics:
        raise ValueError("no winding has both annotation classes")
    macro = {k: float(np.mean([m[k]["balanced_ap"] for m in metrics])) for k in metrics[0]}
    report = dict(partial=a.partial, windings=per_winding, macro_balanced_ap=macro, tested=[r[-1] for r in pairs],
                  incumbent_hashes=incumbent["hashes"])
    (a.out / ("result-partial.json" if a.partial else "result.json")).write_text(json.dumps(report, indent=2) + "\n")
    print("NATIVE_DETAIL_EVAL_DONE", macro, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("pairs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--incumbent", type=Path)
    parser.add_argument("--partial", action="store_true", help="score successful staging only and explicitly mark incomplete coverage")
    args = parser.parse_args()
    if args.action == "evaluate" and args.incumbent is None:
        parser.error("evaluation requires the frozen incumbent")
    torch.set_num_threads(2)
    (freeze if args.action == "freeze" else evaluate)(args)
