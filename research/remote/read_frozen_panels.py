"""Run an optical Greek reader on frozen Aurelian panels and controlled alternatives."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, ImageDraw

from kit.letterread import read
from surface_ablation import HttpReader, array

WEIGHTS = "letters-v2-real"
WEIGHTS_HASH = "44946dadf0195ddb565f097acec0dd1d777af9b6c66d83995c1f4497aa587477"
PUBLISHED_W023 = ("https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1667/segments/"
                   "20240304161941-w023_20240304161941_flatboi/ink-detection/downsampled/"
                   "PHerc1667-20240304161941-2.399um-0.22m-78keV-volume-20251217075048-"
                   "20260417190342-new_canon_autoresearch_recipe-tile256-stride128-ds8.jpg")


def reduce(image):
    h, w = image.shape
    return image.reshape(h // 2, 2, w // 2, 2).mean((1, 3))


def prep(p):
    p = p.astype(np.float32)
    known = np.isfinite(p)
    if not known.any():
        raise ValueError("no predictions")
    lo = np.percentile(p[known], 2)
    return reduce(np.where(known, p, lo))


def official(meta, url):
    rd = HttpReader(32 * 2**20)
    shape = array(rd, meta["ct_source"]).shape[1:]
    blob = rd.get(url, limit=8 * 2**20)
    with Image.open(BytesIO(blob)) as image:
        if max(abs(np.array(image.size[::-1]) * 2 - shape)) > 2:
            raise ValueError(f"comparison image grid differs from registered volume: {image.size} vs {shape}")
        y, x = (i // 2 for i in meta["origin_yx"])
        h, w = (i // 2 for i in meta["shape"])
        crop = np.asarray(image.crop((x, y, x+w, y+h)).convert("L"))
    return crop, sha256(blob).hexdigest()


def published_panel(path, maps, winding="w023"):
    h, w = maps[0][1].shape
    board = Image.new("RGB", (len(maps)*(w+10)+12, h+58), "#edebdf")
    d = ImageDraw.Draw(board)
    d.text((12, 9), f"PHerc1667 {winding} | aligned controls for optical reading", fill="#173339", font_size=17)
    for i, (name, p) in enumerate(maps):
        lo, hi = np.percentile(p, (2, 98))
        view = np.clip((p - lo) / max(hi - lo, 1e-5), 0, 1)
        x = 12+i*(w+10)
        d.text((x, 35), name, fill="#173339", font_size=14)
        board.paste(Image.fromarray(np.rint(255*(1-view)).astype("u1")).convert("RGB"), (x, 54))
    board.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panels", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--letter-pixels", type=int, nargs="+", default=(62, 87))
    p.add_argument("--orientation-check", action="store_true")
    p.add_argument("--reference", type=Path, help="optional whole-winding organizer control JSON")
    a = p.parse_args()
    a.output.mkdir(exist_ok=False)
    source = json.loads((a.panels / "report.json").read_text())
    reference = json.loads(a.reference.read_text()) if a.reference else None
    summary = []
    for meta in source["reports"]:
        w = meta["segment"].split("-")[-1]
        current_ref = reference["source"] if reference and reference["source"]["segment"] == w else None
        if w not in {"w023", "w028"} and not current_ref:
            continue
        with np.load(a.panels / f"{w}-scores.npz", allow_pickle=False) as scores:
            maps = {k: prep(scores[k]) for k in ("center_cnn", "texture", "cnn_sham")}
        official_digest = None
        rows = None
        if current_ref:
            y0, x0 = meta["origin_yx"]
            height, width = meta["shape"]
            rows = []
            for line in reference["lines"]:
                center = line["y"] * 4 - y0
                if 0 <= center < height and any(
                    letter["kept"] and letter["box"][2] * 4 >= x0 and letter["box"][3] * 4 < x0 + width
                    for letter in line["letters"]
                ):
                    rows.append(center / 2)
            if not rows:
                raise ValueError("no supplied reference lines in this crop")
            (a.output / "reference-lines.json").write_text(json.dumps(dict(segment=w, reader_rows=sorted(set(rows)),
                origin_yx=meta["origin_yx"], reference_map_sha256=current_ref["jpg_sha256"]), indent=2) + "\n")
        published_url = current_ref["url"] if current_ref else PUBLISHED_W023 if w == "w023" else None
        if published_url:
            loc = urlsplit(published_url)
            hosts = {"vesuvius-challenge-open-data.s3.amazonaws.com", "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"}
            if loc.scheme != "https" or loc.netloc not in hosts or not loc.path.startswith("/PHerc1667/segments/") or not loc.path.endswith("-ds8.jpg"):
                raise ValueError("unexpected organizer map URL")
            try:
                maps["published"], official_digest = official(meta, published_url)
                if current_ref and official_digest != current_ref["jpg_sha256"]:
                    raise ValueError("organizer map has changed")
            except ValueError as exc:
                print("Official control omitted", str(exc), flush=True)
            if "published" in maps:
                published_panel(a.output / f"{w}-ocr-inputs.png", [("Aurelian", maps["center_cnn"]),
                    ("Texture", maps["texture"]), ("Organizer map", maps["published"])], w)
        for height in a.letter_pixels:
            for k, pixels in maps.items():
                options = dict(letter_px=height, polarity="bright", orientation=a.orientation_check, nulls=6,
                               scale_search=False, columns=1, seed=601, letter_px_fallback=False)
                if rows is not None:
                    options["lines"] = sorted(set(rows))
                if k == "center_cnn":
                    options["control"] = maps["cnn_sham"]
                answer = read(pixels, WEIGHTS, **options)
                if answer["weights"]["sha256"] != WEIGHTS_HASH:
                    raise ValueError("optical reader weights differ")
                control = answer["control"]
                row = dict(winding=w, arm=k, letter_pixels=height, status=control.get("status"),
                           control_status=control.get("control_status"), letters_kept=control.get("letters_kept"),
                           null_letters_kept=control.get("null_letters_kept"))
                summary.append(row)
                (a.output / f"{w}-{height}-{k}.json").write_text(json.dumps(answer, indent=2, ensure_ascii=False) + "\n")
                print(row, flush=True)
        if official_digest:
            (a.output / "organizer-map.json").write_text(json.dumps(dict(url=published_url, sha256=official_digest,
                 pixel_size_um=19.192, coordinates=meta["origin_yx"], alignment="same published plain mesh and acquisition; exact factor-two grid checked"), indent=2) + "\n")
    (a.output / "summary.json").write_text(json.dumps(dict(reader=WEIGHTS, expected_weights_sha256=WEIGHTS_HASH, runs=summary), indent=2) + "\n")
    print("OCR_AUDIT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
