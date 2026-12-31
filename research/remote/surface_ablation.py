"""Bounded surface-conditioned ink transfer with an unchanged reversed-depth control."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from register import DOC, checked_read, locate
from transfer_native_http import HttpReader, array, hf, mesh

PLAN = (
    ("w041", "validation", 5), ("w035", "train", 7), ("w039", "train", 7),
    ("w040", "train", 7), ("pherc0814-46527", "test", 5),
    ("pherc1667-w029", "test", 5), ("pherc1667-w031", "test", 5),
)
SIZE = 128
ENTRIES = {e["name"]: e for e in DOC["entries"]}


def crops(rd, name, split, count, prior):
    e = ENTRIES[name]
    native = e["plane"] == 14
    path = DOC["s3"] + e["surface"] + ("0/" if native else "2/")
    stack = array(rd, path)
    mask_path = e["validation_mask"] or e["supervision_mask"]
    labels, mask = [array(rd, hf + s.removesuffix(".zarray")) for s in (e["inklabels"], mask_path)]
    if labels.shape != mask.shape or labels.shape[1:] != stack.shape[1:]:
        raise ValueError(f"geometry mismatch in {name}: {labels.shape} vs {stack.shape}")
    if native:
        reg = json.loads(Path("native-final", name + ".json").read_text())
        if not reg["passed"]:
            raise ValueError("unverified training winding")
        grid = mesh(rd, reg["mesh"])
    height, width = mask.shape[1:]
    cells = np.array(list(np.ndindex(height // SIZE, width // SIZE))) * SIZE
    rng = np.random.default_rng(721)
    cells = cells[rng.permutation(len(cells))]
    plane = e["plane"]
    center, stride = (14, 1) if native else (54, 4)

    def labels_in(cell):
        y, x = cell
        a, b = [plane, y, x], [plane + 1, y + SIZE, x + SIZE]
        try:
            good = checked_read(mask, a, b)[0] > 0
            if good.sum() < 96:
                return None
            ink = checked_read(labels, a, b)[0] > 0
        except ValueError as error:
            if "missing chunk" not in str(error):
                raise
            return None
        return cell, good, ink

    saved = 0
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(cells), 24):
            for found in pool.map(labels_in, cells[start:start + 24]):
                if found is None:
                    continue
                (y, x), known, label = found
                if native:
                    rr, cc = np.meshgrid(np.linspace(y, y + SIZE - 1, 9), np.linspace(x, x + SIZE - 1, 9))
                    xyz, _, valid = locate(grid, np.column_stack((rr.ravel(), cc.ravel())), (height, width))
                    if not valid.any():
                        continue
                    lo, hi = xyz[valid].min(0) - 96, xyz[valid].max(0) + 96
                    if any(np.all(lo <= h) and np.all(l <= hi) for l, h in prior):
                        continue
                try:
                    raw = checked_read(stack, [center - 4 * stride, y, x], [center + 4 * stride + 1, y + SIZE, x + SIZE])[::stride]
                except ValueError as error:
                    if "missing chunk" not in str(error):
                        raise
                    continue
                if raw.shape != (9, SIZE, SIZE) or raw.std() < 1:
                    continue
                if native:
                    prior.append((lo, hi))
                spacing = 9.362 if native else (9.600 if name.startswith("phercparis4-") else 9.596)
                meta = dict(segment=name, split=split, y=int(y), x=int(x), resolution_um=spacing,
                            raw_sha256=sha256(raw.tobytes()).hexdigest(), surface=path, mask=hf + mask_path)
                yield raw, known, label, meta
                saved += 1
                if saved >= count:
                    return


def features(raw):
    x = raw.astype(np.float32)
    x = (x - np.median(x)) / max(float(np.percentile(x, 90) - np.percentile(x, 10)), 1)
    mid = x[4]
    local = gaussian_filter(mid, 1.3)
    variance = np.maximum(gaussian_filter(mid * mid, 1.3) - local * local, 0)
    base = np.stack((mid, mid - local, np.sqrt(variance), local), axis=-1)
    smooth = gaussian_filter(x, (0, 1.3, 1.3))
    depth = np.concatenate((x - smooth, x - x.mean(0), np.diff(smooth, axis=0)), axis=0)
    return base, np.concatenate([base, depth.transpose(1, 2, 0)], axis=-1)


def fit(train):
    rng = np.random.default_rng(211)
    x, y = [], []
    for raw, known, label, _ in train:
        idx = np.flatnonzero(known)
        idx = rng.choice(idx, min(1400, len(idx)), replace=False)
        x.append(features(raw)[1].reshape(SIZE * SIZE, -1)[idx])
        y.append(label.ravel()[idx])
    xx, yy = np.concatenate(x), np.concatenate(y)
    if not yy.any() or yy.all():
        raise ValueError("missing training class")
    models = []
    for columns in (4, xx.shape[1]):
        tree = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=10, class_weight="balanced", random_state=211, n_jobs=2)
        models.append(tree.fit(xx[:, :columns], yy))
    return models


def scores(raw, models):
    base, depth = features(raw)
    rev = features(raw[::-1])[1]
    return {"intensity": raw[4] / 255, **{
        key: tree.predict_proba(x.reshape(SIZE * SIZE, -1))[:, 1].reshape(SIZE, SIZE)
        for key, tree, x in zip(("texture", "depth", "reversed"), (*models, models[1]), (base, depth, rev))
    }}


def render(items, out):
    width, height = 250, 250
    im = Image.new("RGB", (5 * width + 36, 66 + len(items) * (height + 43)), "#eeece3")
    draw = ImageDraw.Draw(im)
    draw.text((15, 12), "Aurelian | Surface-conditioned ink transfer", fill="#143435", font_size=21)
    for i, field in enumerate(("Central CT", "Texture", "Depth profile", "Reversed depth", "Reviewed label")):
        draw.text((15 + i * width, 42), field, fill="#143435", font_size=15)
    for i, (raw, known, lab, m, pred) in enumerate(items):
        lo, hi = np.percentile(raw[4], [2, 98])
        gray = 1 - np.clip((raw[4] - lo) / max(hi - lo, 1), 0, 1)
        views = [gray, pred["texture"], pred["depth"], pred["reversed"], np.where(known, lab, 0.23)]
        y = 66 + i * (height + 43)
        for j, pixels in enumerate(views):
            img = Image.fromarray(np.rint((1 - pixels) * 255).astype("u1")).resize((239, 239))
            im.paste(img, (15 + j * width, y))
        bar = round(500 / m["resolution_um"] * 239 / SIZE)
        draw.line((27, y + 220, 27 + bar, y + 220), fill="white", width=3)
        draw.text((27, y + 199), "0.5 mm", fill="white", font_size=12, stroke_width=1, stroke_fill="black")
        draw.text((15, y + 245), f"{m['segment']} | y={m['y']} x={m['x']} | {m['resolution_um']:.3f} um/pixel | Gray in labels = unreviewed", fill="#143435", font_size=14)
    im.save(out)


def main():
    if sys.platform != "linux":
        raise SystemExit("stage only on remote Linux")
    out = Path(sys.argv[1]); out.mkdir()
    rd = HttpReader(5 * 2**30, Path("papyrus-label-aliases.json"))
    prior = []
    rows = defaultdict(list)
    for name, split, count in PLAN:
        for item in crops(rd, name, split, count, prior):
            raw, known, label, meta = item
            np.savez_compressed(out / f"{name}-{len(rows[split]):03}.npz", raw=raw, known=known, label=label, metadata=json.dumps(meta))
            print(item[-1], int((item[1] & item[2]).sum()), int((item[1] & ~item[2]).sum()), flush=True)
            rows[split].append(item)
        print(name, "staged", len(rows[split]), "bytes", rd.used, flush=True)
    if len({r[3]["segment"] for r in rows["train"]}) < 2 or not rows["validation"]:
        raise ValueError("insufficient training or validation winding coverage")
    models = fit(rows["train"])
    groups = defaultdict(list)
    panels = []
    for split in ("validation", "test"):
        used = set()
        for raw, known, label, meta in rows[split]:
            pred = scores(raw, models)
            name = meta["segment"]
            groups[name].append((label[known], {k: v[known] for k, v in pred.items()}))
            if split == "test" and name not in used:
                used.add(name)
                panels.append((raw, known, label, meta, pred))
    result = {}
    for name, group in groups.items():
        truth = np.concatenate([y for y, _ in group])
        w = np.concatenate([np.full(len(y), 1 / len(y)) for y, _ in group])
        metrics = {}
        if truth.any() and not truth.all():
            for k in group[0][1]:
                p = np.concatenate([pred[k] for _, pred in group])
                metrics[k] = dict(ap=average_precision_score(truth, p), crop_balanced_ap=average_precision_score(truth, p, sample_weight=w), auc=roc_auc_score(truth, p))
        result[name] = dict(crops=len(group), ink=int(truth.sum()), blanks=int((~truth).sum()), scores=metrics)
    manifest = {split: [r[3] for r in part] for split, part in rows.items()}
    (out / "result.json").write_text(json.dumps(dict(results=result, manifest=manifest, bytes=rd.used), indent=2) + "\n")
    render(panels, out / "depth-ablation.png")
    print("SURFACE_ABLATION_DONE", result, flush=True)


if __name__ == "__main__":
    main()
