"""Fit paired surface CNNs and texture controls. Score frozen models on another scroll."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from ink_multisource import summarize
from stage_ink_cross_scroll import PARIS_TRAIN, PHERC1667_TEST
from surface_ablation import features, fit, scores

NATIVE_TRAIN = {"w035", "w039", "w040"}
VALIDATION = {"w041", "pherc0814-46527"}
STEPS = 640
SEED = 6119


class SlabNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels, 16, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(16, 24, 3, dilation=2, padding=2), nn.SiLU(),
                                 nn.Conv2d(24, 16, 3, dilation=3, padding=3), nn.SiLU(),
                                 nn.Conv2d(16, 1, 1))

    def forward(self, x):
        return self.net(x)[:, 0]


def rows(path, allowed):
    output = []
    keys = set()
    for f in sorted(path.glob("*.npz")):
        with np.load(f, allow_pickle=False) as archive:
            m = json.loads(str(archive["metadata"]))
            if m["segment"] not in allowed:
                continue
            raw, mask, label = [archive[key] for key in ("raw", "known", "label")]
        key = (m["segment"], m["y"], m["x"])
        if key in keys or raw.shape != (9, 128, 128) or raw.dtype != np.uint8:
            raise ValueError("invalid or duplicated slab")
        keys.add(key)
        if mask.shape != raw.shape[1:] or label.shape != mask.shape or not mask.any():
            raise ValueError("invalid label geometry")
        if sha256(raw.tobytes()).hexdigest() != m["raw_sha256"]:
            raise ValueError("tile byte digest differs")
        output.append((raw, mask, label, m))
    if {r[3]["segment"] for r in output} != set(allowed):
        raise ValueError(f"missing required winding in {path}")
    return output


def image(raw, depth):
    x = raw if depth else raw[4:5]
    lo, hi = np.percentile(x, (5, 95))
    return torch.from_numpy(((x.astype(np.float32) - (lo + hi) / 2) / max(hi - lo, 1)).astype(np.float32))[None]


@torch.inference_mode()
def forward(net, raw, depth):
    x = image(raw, depth)
    primary = net(x).sigmoid()
    return ((primary + net(x.flip(1)).sigmoid()) / 2 if depth else primary)[0].numpy()


def score_validation(net, validation, depth):
    seg = defaultdict(list)
    for raw, mask, label, meta in validation:
        seg[meta["segment"]].append((label[mask], {"cnn": forward(net, raw, depth)[mask]}))
    return float(np.mean([summarize(g)["metrics"]["cnn"]["balanced_ap"] for g in seg.values()]))


def train_cnn(training, validation, depth, out, model_factory=SlabNet, steps=STEPS):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = model_factory(9 if depth else 1)
    optim = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)
    batches, weight = [], []
    for group in training:
        batches.append([(image(raw, depth), torch.from_numpy(mask & label), torch.from_numpy(mask & ~label)) for raw, mask, label, _ in group])
        incidence = [np.mean([bool(r[i].any()) for r in batches[-1]]) for i in (1, 2)]
        if min(incidence) <= 0:
            raise ValueError("each source needs both classes")
        weight.append(0.5 / np.array(incidence))
    log = []
    best = -1.0
    for step in range(1, steps + 1):
        i = (step - 1) % len(batches)
        x, ink, blank = batches[i][rng.integers(len(batches[i]))]
        if depth and rng.integers(2):
            x = x.flip(1)
        if rng.integers(2):
            x, ink, blank = x.flip(2), ink.flip(0), blank.flip(0)
        if rng.integers(2):
            x, ink, blank = x.flip(3), ink.flip(1), blank.flip(1)
        model.train()
        logits = model(x)[0]
        loss = weight[i][0] * F.softplus(-logits[ink]).sum() / max(1, int(ink.sum()))
        loss = loss + weight[i][1] * F.softplus(logits[blank]).sum() / max(1, int(blank.sum()))
        optim.zero_grad()
        loss.backward()
        optim.step()
        if step % 80 == 0:
            model.eval()
            score = score_validation(model, validation, depth)
            log.append(dict(step=step, mean_winding_ap=score))
            print(out.name, step, score, flush=True)
            if score > best:
                best = score
                torch.save(dict(model=model.state_dict(), step=step, score=score), out)
    return log


def freeze(a):
    a.out.mkdir(exist_ok=False)
    native = rows(a.native, NATIVE_TRAIN)
    paris = rows(a.paris, PARIS_TRAIN)
    val = rows(a.native, VALIDATION)
    logs = {name: train_cnn([native, paris], val, depth, a.out / f"{name}.pt")
            for name, depth in (("center_cnn", False), ("depth_cnn", True))}
    # Train the matched texture comparator on the same pixels and crops, from one plane.
    texture, _ = fit([(np.repeat(raw[4:5], 9, axis=0), mask, truth, meta) for raw, mask, truth, meta in native + paris])
    joblib.dump(texture, a.out / "texture.joblib", compress=3)
    hashes = {f.name: sha256(f.read_bytes()).hexdigest() for f in a.out.iterdir()}
    result = dict(train=[r[3] for r in native + paris], validation=[r[3] for r in val], external=list(PHERC1667_TEST),
                  seed=SEED, steps_per_arm=STEPS, scores=logs, hashes=hashes)
    (a.out / "frozen.json").write_text(json.dumps(result, indent=2) + "\n")
    print("MODELS_FROZEN", len(native), len(paris), len(val), flush=True)


def paired(group, control, seed):
    rng = np.random.default_rng(seed)
    n = len(group)
    delta = []
    for _ in range(400):
        pick = [group[i] for i in rng.integers(0, n, size=n)]
        y = np.concatenate([i[0] for i in pick])
        if not y.any() or y.all():
            continue
        w = np.concatenate([np.full(len(item[0]), 1 / len(item[0])) for item in pick])
        ap = [average_precision_score(y, np.concatenate([e[1][k] for e in pick]), sample_weight=w)
              for k in ("depth_cnn", control)]
        delta.append(ap[0] - ap[1])
    return np.percentile(delta, [2.5, 97.5]).tolist() if delta else None


def test(a):
    f = json.loads((a.out / "frozen.json").read_text())
    if f["external"] != list(PHERC1667_TEST) or any(r["segment"].startswith("pherc1667") for r in f["train"] + f["validation"]):
        raise ValueError("test object entered training or validation")
    if any(sha256((a.out / name).read_bytes()).hexdigest() != digest for name, digest in f["hashes"].items()):
        raise ValueError("checkpoint differs from frozen record")
    nets = {}
    for key, depth in (("center_cnn", False), ("depth_cnn", True)):
        net = SlabNet(9 if depth else 1)
        net.load_state_dict(torch.load(a.out / (key + ".pt"), weights_only=True)["model"])
        nets[key] = net.eval()
    matched = joblib.load(a.out / "texture.joblib")
    released_hash = sha256((a.native / "models.joblib").read_bytes()).hexdigest()
    if released_hash != (a.native / "models.sha256").read_text().split()[0]:
        raise ValueError("public comparator digest mismatch")
    released = joblib.load(a.native / "models.joblib")
    tested, manifest = defaultdict(list), []
    for raw, keep, truth, meta in rows(a.target, PHERC1667_TEST):
        base, _ = features(np.repeat(raw[4:5], 9, axis=0))
        if matched.n_features_in_ != base.shape[-1]:
            raise ValueError("frozen texture model feature count differs")
        old = scores(raw, released)
        pred = {"intensity": raw[4] / 255, "released_texture": old["texture"], "released_depth": old["depth"],
                "matched_texture": matched.predict_proba(base.reshape(-1, base.shape[-1]))[:, 1].reshape(keep.shape)}
        for key, net in nets.items():
            pred[key] = forward(net, raw, key == "depth_cnn")
        tested[meta["segment"]].append((truth[keep], {key: p[keep] for key, p in pred.items()}))
        manifest.append(meta)
    result = {k: summarize(v) for k, v in tested.items()}
    for i, (name, group) in enumerate(tested.items()):
        if result[name]["metrics"]:
            result[name]["depth_minus_matched_texture_interval"] = paired(group, "matched_texture", SEED+i)
        print(name, result[name], flush=True)
    report = dict(per_winding=result, held_out=manifest, released_texture_sha256=released_hash)
    (a.out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print("CROSS_SCROLL_COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "test"))
    for name in ("native", "paris", "target", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    (freeze if args.action == "freeze" else test)(args)
