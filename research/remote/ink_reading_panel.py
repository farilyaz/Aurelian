"""Render frozen model detections on registered CT with matched reading controls."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import find_objects, label
import torch

from ink_cross_scroll import SlabNet, VALIDATION, forward, rows
from surface_ablation import DOC, ENTRIES, HttpReader, array, checked_read, features, hf

MODELS = ("center_cnn", "depth_cnn", "texture")
HEIGHT, WIDTH = 512, 768
PATCH, STEP = 128, 96
SPACING_UM = 9.596


def predictors(raw, nets, texture):
    base, _ = features(np.repeat(raw[4:5], 9, axis=0))
    return {name: forward(net, raw, name == "depth_cnn") for name, net in nets.items()} | {
        "texture": texture.predict_proba(base.reshape(-1, base.shape[-1]))[:, 1].reshape(raw.shape[1:])}


def calibration(native, nets, texture):
    values = {k: [] for k in MODELS}
    weights = []
    for raw, mask, ink, _ in rows(native, VALIDATION):
        blank = mask & ~ink
        if not blank.any():
            continue
        weights.append(np.full(blank.sum(), 1 / blank.sum()))
        for k, pred in predictors(raw, nets, texture).items():
            values[k].append(pred[blank])
    w = np.concatenate(weights)
    out = {}
    for key, parts in values.items():
        p = np.concatenate(parts)
        order = np.argsort(p)
        i = np.searchsorted(np.cumsum(w[order]), 0.90 * w.sum())
        out[key] = float(p[order[min(i, len(order) - 1)]])
    return out


def load_roi(rd, name, focus, origin=None):
    entry = ENTRIES[name]
    zarr_path = DOC["s3"] + entry["surface"] + "2/"
    ct = array(rd, zarr_path)
    mask_path = hf + (entry["validation_mask"] or entry["supervision_mask"])
    ink_path = hf + entry["inklabels"]
    mask, ink = (array(rd, p.removesuffix(".zarray")) for p in (mask_path, ink_path))
    if ct.shape != (109, *mask.shape[1:]) or mask.shape != ink.shape:
        raise ValueError("unaligned CT and ink arrays")
    y0 = max(0, min((focus[0] + 64 - HEIGHT // 2) // 128, (ct.shape[1] - HEIGHT) // 128)) * 128
    x0 = max(0, min((focus[1] + 64 - WIDTH // 2) // 128, (ct.shape[2] - WIDTH) // 128)) * 128
    if origin is not None:
        y0, x0 = origin
        if min(y0, x0) < 0 or y0 % 128 or x0 % 128 or y0 + HEIGHT > ct.shape[1] or x0 + WIDTH > ct.shape[2]:
            raise ValueError("unaligned or out-of-bounds forced origin")
    buf = np.zeros((9, HEIGHT, WIDTH), dtype="u1")
    valid, truth, reviewed = (np.zeros((HEIGHT, WIDTH), bool) for _ in range(3))
    for y in range(0, HEIGHT, 128):
        for x in range(0, WIDTH, 128):
            i, j = y + y0, x + x0
            sl = np.s_[y:y+128, x:x+128]
            try:
                buf[:, sl[0], sl[1]] = checked_read(ct, (38, i, j), (71, i+128, j+128))[::4]
            except ValueError as error:
                if "missing chunk" not in str(error):
                    raise
                continue
            valid[sl] = True
            try:
                reviewed[sl] = checked_read(mask, (10, i, j), (11, i+128, j+128))[0] > 0
                if reviewed[sl].any():
                    truth[sl] = checked_read(ink, (10, i, j), (11, i+128, j+128))[0] > 0
            except ValueError as error:
                if "missing chunk" not in str(error):
                    raise
                reviewed[sl] = False
    return buf, valid, reviewed, truth, dict(segment=name, origin_yx=[y0, x0], shape=[HEIGHT, WIDTH],
            ct_source=zarr_path, mask_source=mask_path, label_source=ink_path, ct_sha256=sha256(buf.tobytes()).hexdigest())


def scan(raw, valid, nets, texture):
    total = {k: np.zeros(valid.shape, dtype="f4") for k in (*MODELS, "cnn_sham")}
    count = np.zeros(valid.shape, dtype="f4")
    edge = np.arange(PATCH)
    radius = max(getattr(net, "receptive_radius", 6) for net in nets.values())
    step = min(STEP, PATCH - 2 * radius)
    margin = radius + 10
    if step < 1:
        raise ValueError("network receptive field exceeds the inference patch")
    ramp = np.clip((np.minimum(edge, edge[::-1]) - radius + 1) / 11, 0, 1)
    for y in sorted(set(range(0, HEIGHT - PATCH + 1, step)) | {HEIGHT - PATCH}):
        for x in sorted(set(range(0, WIDTH - PATCH + 1, step)) | {WIDTH - PATCH}):
            sl = np.s_[y:y+PATCH, x:x+PATCH]
            if not valid[sl].all():
                continue
            wy, wx = ramp.copy(), ramp.copy()
            if y == 0: wy[:margin] = 1
            if x == 0: wx[:margin] = 1
            if y + PATCH == HEIGHT: wy[-margin:] = 1
            if x + PATCH == WIDTH: wx[-margin:] = 1
            w = wy[:, None] * wx
            data = raw[:, sl[0], sl[1]]
            output = predictors(data, nets, texture)
            # This keeps the intensity histogram but destroys the local CT structure.
            rnd = np.random.default_rng(987 + y * WIDTH + x)
            shuffled = data.copy()
            shuffled[4] = rnd.permutation(shuffled[4].ravel()).reshape(PATCH, PATCH)
            output["cnn_sham"] = forward(nets["center_cnn"], shuffled, False)
            for k, pred in output.items():
                total[k][sl] += pred * w
            count[sl] += w
    return {k: np.divide(s, count, out=np.full_like(s, np.nan), where=count > 0) for k, s in total.items()}, count > 0


def panel(out, raw, pred, truth, reviewed, valid, info):
    # Ink scores share the same fixed dark-ink palette. The CT gets its own intensity contrast.
    data = raw[4]
    lo, hi = np.percentile(data[valid], (3, 97))
    gray = np.clip((data.astype(float) - lo) / max(hi-lo, 1), 0, 1)
    panels = [("Center CT", gray), ("Center CNN", 1 - pred["center_cnn"]), ("Matched texture", 1 - pred["texture"]),
              ("Depth CNN", 1 - pred["depth_cnn"]), ("Shuffled CT control", 1 - pred["cnn_sham"]),
              ("Reviewed ink", np.where(reviewed, ~truth, 0.65).astype(float))]
    w = 384 if WIDTH <= 768 else 600
    h = round(w * HEIGHT / WIDTH)
    board = Image.new("RGB", (3*w+44, 2*h+113), "#edebdf")
    brush = ImageDraw.Draw(board)
    brush.text((14, 10), f"Aurelian | PHerc1667 {info['segment'].split('-')[-1]} | crop y,x {info['origin_yx']}", fill="#163536", font_size=20)
    for i, (name, image) in enumerate(panels):
        image = np.nan_to_num(image, nan=0.65)
        tile = Image.fromarray(np.rint(image*255).astype("u1")).resize((w, h))
        x, y = 14+(i%3)*(w+10), 63+(i//3)*(h+30)
        board.paste(tile.convert("RGB"), (x, y))
        brush.text((x, y-19), name, fill="#163536", font_size=14)
        if i == 0:
            brush.line((x+12, y+h-16, x+12+round(500/SPACING_UM*w/WIDTH), y+h-16), fill="white", width=2)
    brush.text((14, 2*h+94), "0.5 mm bar on CT. Gray in the mask means unreviewed. Scores are frozen and share the same scale.", fill="#163536")
    board.save(out)


def components(path, p, threshold, reviewed, truth, info):
    tagged, _ = label(p > threshold, structure=np.ones((3, 3)))
    records = []
    for i, box in enumerate(find_objects(tagged), 1):
        if box is None:
            continue
        inside = tagged[box] == i
        n = int(inside.sum())
        if n < 35:
            continue
        y, x = box
        records.append((info["segment"], x.start + info["origin_yx"][1], y.start + info["origin_yx"][0],
                        x.stop-x.start, y.stop-y.start, n, int((inside & reviewed[box]).sum()),
                        int((inside & reviewed[box] & truth[box]).sum())))
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("segment", "x", "y", "width", "height", "pixels", "reviewed_pixels", "annotated_ink_pixels"))
        w.writerows(sorted(records, key=lambda r: (-r[5], r[2], r[1])))
    return len(records)


def main():
    global HEIGHT, WIDTH
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "heldout", "models", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--windings", nargs="+", default=("w023", "w028", "w013"), choices=("w023", "w028", "w013"))
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--origin-yx", type=int, nargs=2, metavar=("ROW", "COLUMN"))
    p.add_argument("--reflect-model", type=Path, help="frozen reflected-context candidate directory")
    a = p.parse_args()
    if not (128 <= a.height <= 1280 and 128 <= a.width <= 3072 and a.height % 128 == a.width % 128 == 0):
        p.error("use 128-pixel-aligned dimensions within 1280 by 3072")
    if a.origin_yx is not None and len(a.windings) != 1:
        p.error("a forced origin belongs to one winding")
    HEIGHT, WIDTH = a.height, a.width
    torch.set_num_threads(2)
    f = json.loads((a.models / "frozen.json").read_text())
    for key, digest in f["hashes"].items():
        if sha256((a.models / key).read_bytes()).hexdigest() != digest:
            raise ValueError("frozen model digest mismatch")
    nets = {}
    for key, channels in (("center_cnn", 1), ("depth_cnn", 9)):
        model = SlabNet(channels).eval()
        model.load_state_dict(torch.load(a.models / f"{key}.pt", weights_only=True)["model"])
        nets[key] = model
    if a.reflect_model:
        from ink_reflect_train import candidate_factory
        candidate_record = json.loads((a.reflect_model / "frozen.json").read_text())
        checkpoint = a.reflect_model / "reflect.pt"
        if sha256(checkpoint.read_bytes()).hexdigest() != candidate_record["checkpoint_sha256"]:
            raise ValueError("candidate checkpoint digest differs")
        if any(r["segment"].startswith("pherc1667") for r in candidate_record["train"] + candidate_record["validation"]):
            raise ValueError("candidate used evaluation scroll")
        model = candidate_factory(candidate_record)(1).eval()
        model.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
        nets["center_cnn"] = model
    texture = joblib.load(a.models / "texture.joblib")
    thresholds = calibration(a.native, nets, texture)
    a.out.mkdir()
    (a.out / "thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n")
    selection = json.loads((a.heldout / "manifest.json").read_text())
    index = Path("papyrus-label-aliases.json")
    rd = HttpReader(2*2**30, index if index.is_file() else None)
    reports = []
    for winding in a.windings:
        name = "pherc1667-" + winding
        tile = max((m for m in selection if m["segment"] == name), key=lambda m: (m["ink"], -m["y"], -m["x"]))
        raw, valid, reviewed, truth, info = load_roi(rd, name, (tile["y"], tile["x"]), a.origin_yx)
        info["center_checkpoint_sha256"] = candidate_record["checkpoint_sha256"] if a.reflect_model else f["hashes"]["center_cnn.pt"]
        info["tiling_radius"] = max(getattr(net, "receptive_radius", 6) for net in nets.values())
        info["tiling_step"] = min(STEP, PATCH - 2 * info["tiling_radius"])
        pred, covered = scan(raw, valid, nets, texture)
        if not covered.any():
            raise ValueError("no scored ROI pixels")
        panel(a.out / f"{winding}-panel.png", raw, pred, truth, reviewed, valid, info)
        # Save only model predictions for reviewers, with untouched NaNs outside coverage.
        np.savez_compressed(a.out / f"{winding}-scores.npz", **{k: p.astype("f2") for k, p in pred.items()})
        use = reviewed & covered
        pos, neg = use & truth, use & ~truth
        info.update(selected_tile=tile if a.origin_yx is None else None, forced_origin=a.origin_yx,
                    reviewed_ink=int(pos.sum()), reviewed_blank=int(neg.sum()), valid_prediction=int(covered.sum()), metrics={})
        for name, arr in pred.items():
            cut = thresholds["center_cnn" if name == "cnn_sham" else name]
            pred_ink = (arr > cut) & covered
            info["metrics"][name] = dict(ink_detected=int((pred_ink & pos).sum()), blank_flagged=int((pred_ink & neg).sum()))
        info["center_components"] = components(a.out / f"{winding}-regions.csv", pred["center_cnn"], thresholds["center_cnn"], reviewed, truth, info)
        reports.append(info)
        (a.out / "report.json").write_text(json.dumps(dict(reports=reports, bytes=rd.used, spacing_um=SPACING_UM), indent=2) + "\n")
        print(winding, info["reviewed_ink"], info["reviewed_blank"], info["metrics"], flush=True)
    print("READING_PANELS_READY", flush=True)


if __name__ == "__main__":
    main()
