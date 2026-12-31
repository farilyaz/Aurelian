"""Train only on reviewed local 96-cube records. No network or account access."""

import argparse
import json
import time
import random
import hashlib
from pathlib import Path
import numpy as np
import torch
from rotations import rotate
import paris
from ink import InkNet, slab_loss, SIDE

HERE = Path(__file__).resolve().parent


def validate(rows, *, require_train=True):
    volumes = {row["volume"] for row in rows}
    if len(volumes) > 1:
        if volumes != {paris.VOL, "20250728140407"}:
            raise ValueError("unapproved mixed training sources")
        names, digests = set(), set()
        for row in rows:
            if row["file"] in names or row["sha256"] in digests:
                raise ValueError("duplicate file or digest across sources")
            names.add(row["file"])
            digests.add(row["sha256"])
            if row["volume"] == paris.VOL and row["pool"] != 2:
                raise ValueError("multiscroll training uses pooled 9.6 µm Paris4")
            if any(type(row[k]) != int or row[k] < 0 for k in ("positives", "blanks")):
                raise ValueError("invalid label counts")
        for volume in sorted(volumes):
            validate(
                [r for r in rows if r["volume"] == volume], require_train=require_train
            )
        return
    doc = json.loads((HERE / "sources.json").read_text())
    groups = {r["name"]: r["group"] for r in doc["entries"] if r["plane"] == 14}
    shapes = doc["metadata"]["shape"]
    seen = {}
    files = set()
    hashes = set()
    linked = {}
    if not rows:
        raise ValueError("no reviewed examples")
    direct = rows[0]["volume"] == paris.VOL
    if direct:
        scale = rows[0]["pool"]
        if scale not in (1, 2):
            raise ValueError("bad pooling")
        shapes = [s // scale for s in paris.SHAPE]
        groups = {f"Paris4-{s}": s for s in ("train", "val", "test")}
        ids = set()
    for row in rows:
        if "file" in row:
            f = row["file"]
            if (
                Path(f).name != f
                or not f.endswith(".npz")
                or f in files
                or row["sha256"] in hashes
            ):
                raise ValueError("duplicate file, digest or invalid path")
            files.add(f)
            hashes.add(row["sha256"])
        if direct:
            if (
                row["volume"] != paris.VOL
                or row["segment"] != "Paris4-" + row["split"]
                or row["pool"] != scale
                or row["um"] != 4.8 * scale
                or row["labels_sha256"] != paris.SHA
                or row["level1_origin_zyx"] != [v * scale for v in row["origin_zyx"]]
            ):
                raise ValueError("Paris4 coordinate or provenance mismatch")
            for comp in row.get("component_ids", []):
                if linked.setdefault(comp, row["split"]) != row["split"]:
                    raise ValueError("linked annotation crosses split")
            if (
                not row["point_ids"]
                or any(type(i) != int or i < 1 for i in row["point_ids"])
                or len(set(row["point_ids"])) != len(row["point_ids"])
                or ids.intersection(row["point_ids"])
            ):
                raise ValueError("missing or repeated point IDs")
            ids.update(row["point_ids"])
        elif (
            row["volume"] != "20250728140407"
            or row["segment"] not in groups
            or row["registration_checked"] is not True
        ):
            raise ValueError("only reviewed native PHerc0139 examples are allowed")
        split = row["split"]
        if split not in ("train", "val", "test"):
            raise ValueError("split")
        if seen.setdefault(groups[row["segment"]], split) != split:
            raise ValueError("segment leakage")
        o = row["origin_zyx"]
        if len(o) != 3 or any(
            type(i) != int or i < 0 or i + SIDE > n for i, n in zip(o, shapes)
        ):
            raise ValueError("bounds")
    # Enforce a 96-voxel guard band across splits and disjoint crops within each split.
    bins = {}
    for row in rows:
        from itertools import product

        o = row["origin_zyx"]
        for key in product(
            *(range(x // SIDE, (x + 2 * SIDE - 1) // SIDE + 1) for x in o)
        ):
            peers = bins.setdefault(key, [])
            for a, s in peers:
                if max(abs(x - y) for x, y in zip(o, a)) < (
                    SIDE if s == row["split"] else 2 * SIDE
                ):
                    raise ValueError("crop leakage")
            peers.append((o, row["split"]))
    if require_train and not {"train", "val"} <= set(seen.values()):
        raise ValueError("need separate validation")


def sample(base, row, dev):
    if (base / row["file"]).is_symlink():
        raise ValueError("symlink")
    path = (base / row["file"]).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError("path")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("digest")
    with np.load(path, allow_pickle=False) as d:
        x, p, n = [torch.from_numpy(d[k]).to(dev) for k in ("raw", "bags", "blank")]
    if x.shape != (SIDE,) * 3 or x.dtype != torch.uint8 or p.ndim != 2 or n.ndim != 1:
        raise ValueError("invalid record")
    if (
        p.dtype != torch.int64
        or n.dtype != torch.int64
        or p.shape[1] == 0
        or (p < -1).any()
        or (p[:, 0] < 0).any()
        or (n < 0).any()
        or (p >= SIDE**3).any()
        or (n >= SIDE**3).any()
        or torch.isin(p, n).any()
        or n.unique().numel() != len(n)
    ):
        raise ValueError("bad or conflicting sparse indices")
    if row["volume"] == paris.VOL:
        if (
            p.shape[1] != 1
            or p.unique().numel() != len(p)
            or len(p) != row["positives"]
            or len(n) != row["blanks"]
            or len(p) + len(n) > len(row["point_ids"])
        ):
            raise ValueError("incorrect Paris4 supervision")
    if not n.numel() and not (p >= 0).any():
        raise ValueError("empty record")
    return x[None, None], p, n


def run(manifest, out, steps, minutes, device, mode="slab"):
    started = time.monotonic()
    rows = [json.loads(s) for s in manifest.read_text().splitlines()]
    validate(rows)
    if any(r.get("bag_layout") != "center-first" for r in rows):
        raise ValueError("center-first layout required")
    if any(r["volume"] == paris.VOL for r in rows) and mode == "slab":
        raise ValueError("Use center or rotate for direct point labels")
    train, val = [
        [r for r in rows if r["split"] == split] for split in ("train", "val")
    ]
    random.seed(731)
    torch.manual_seed(731)
    net = InkNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    out.mkdir(exist_ok=False)
    (out / "manifest.jsonl").write_bytes(manifest.read_bytes())
    best = float("inf")

    rot_rng = random.Random(490)
    direct = any(r["volume"] == paris.VOL for r in rows)
    mixed = len({r["volume"] for r in rows}) > 1

    def balance(part):
        # Equal total weight per class, equal weight per occupied crop within each class.
        counts = [sum(r[key] > 0 for r in part) for key in ("positives", "blanks")]
        if min(counts) == 0:
            raise ValueError("single-class partition")
        return tuple(len(part) / n for n in counts)

    def by_volume(part):
        return {
            vol: [r for r in part if r["volume"] == vol]
            for vol in sorted({r["volume"] for r in part})
        }

    train_groups = by_volume(train)
    val_groups = by_volume(val)
    previews = {}
    for vol, group in val_groups.items():
        preview = group if len(group) <= 32 else random.Random(781).sample(group, 32)
        if direct:
            for key in ("positives", "blanks"):
                if not any(r[key] for r in preview):
                    candidate = next((r for r in group if r[key]), None)
                    if candidate is None:
                        raise ValueError(f"no validation class {key} in {vol}")
                    preview.append(candidate)
        previews[vol] = preview
    if direct:
        weights = {
            True: {v: balance(g) for v, g in train_groups.items()},
            False: {v: balance(g) for v, g in previews.items()},
        }

    def objective(row):
        x, p, n = sample(manifest.parent, row, device)
        if mode == "rotate" and net.training:
            x, p, n = rotate(x, p, n, rot_rng.randrange(24))
        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=device == "cuda" and torch.cuda.is_bf16_supported(),
        ):
            logits = net(x)
        if direct:
            wp, wn = weights[net.training][row["volume"]]
            return wp * slab_loss(logits.float(), p[:, :1], n, neg_weight=wn / wp)
        return slab_loss(
            logits.float(), p[:, :1] if mode != "slab" or not net.training else p, n
        )

    queues = {volume: [] for volume in train_groups}
    volumes = list(train_groups)
    source_updates = dict.fromkeys(volumes, 0)
    completed = 0
    start_updates = time.monotonic()
    for step in range(1, steps + 1):
        if time.monotonic() - started >= minutes * 60:
            break
        net.train()
        opt.zero_grad()
        volume = volumes[(step - 1) % len(volumes)]
        queue = queues[volume]
        if not queue:
            queue.extend(train_groups[volume])
            random.shuffle(queue)
        v = objective(queue.pop())
        source_updates[volume] += 1
        if not torch.isfinite(v):
            raise ValueError("nonfinite")
        v.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        completed = step
        if step == 1 or step % 250 == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                score = float(
                    torch.stack(
                        [
                            torch.stack([objective(r) for r in preview]).mean()
                            for preview in previews.values()
                        ]
                    ).mean()
                )
            print(
                step,
                round(float(v.detach()), 5),
                round(score, 5),
                round(time.monotonic() - started, 2),
                flush=True,
            )
            if score < best:
                best = score
                torch.save(
                    {
                        "model": net.state_dict(),
                        "step": step,
                        "validation_loss": score,
                        "mode": mode,
                        "manifest_sha256": hashlib.sha256(
                            manifest.read_bytes()
                        ).hexdigest(),
                    },
                    out / "best.pt",
                )
    duration = time.monotonic() - start_updates
    report = dict(
        mode=mode,
        device=device,
        requested=steps,
        completed=completed,
        train_crops=len(train),
        source_updates=source_updates,
        volume_balanced=mixed,
        elapsed_seconds=duration,
        updates_per_second=completed / max(duration, 1e-9),
        best_validation_loss=best,
    )
    if not np.isfinite(best):
        raise RuntimeError("no valid checkpoint")
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("manifest", type=Path)
    c.add_argument("output", type=Path)
    c.add_argument("--mode", choices=["center", "slab", "rotate"], default="slab")
    c.add_argument("--steps", type=int, default=2)
    c.add_argument("--minutes", type=float, default=3)
    c.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = c.parse_args()
    torch.set_num_threads(2)
    run(args.manifest, args.output, args.steps, args.minutes, args.device, args.mode)
