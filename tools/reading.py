"""Validate a human transcription ledger and emit a reviewable Markdown table."""

import argparse
import csv
from pathlib import Path
import unicodedata

FIELDS = ("scroll", "winding", "column", "line", "image", "x", "y", "width", "height", "status", "reading", "reviewer")
STATES = {"visible", "unclear", "gap", "editorial"}


def convert(src):
    reader = csv.DictReader(src)
    if tuple(reader.fieldnames or []) != FIELDS:
        raise ValueError("unexpected ledger columns")
    result = []
    for row in reader:
        if any(row[k] is None for k in FIELDS) or None in row:
            raise ValueError("malformed row")
        if not all(row[k].strip() for k in ("scroll", "winding", "column", "line", "image", "reviewer")):
            raise ValueError("missing image provenance or reviewer")
        state = row["status"]
        if state not in STATES:
            raise ValueError("unknown reading status")
        x, y, w, h = (int(row[k]) for k in ("x", "y", "width", "height"))
        if min(x, y) < 0 or min(w, h) <= 0:
            raise ValueError("invalid image extent")
        reading = unicodedata.normalize("NFC", row["reading"].strip())
        if (state == "gap") != (reading == ""):
            raise ValueError("gaps carry no transcription and other states require text")
        result.append((row, f"{x},{y} · {w}×{h}", reading))
    return result


def clean(s):
    return s.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with a.ledger.open(encoding="utf-8", newline="") as src:
        rows = convert(src)
    lines = ["# Transcription evidence", "", "| Scroll / winding | Column / line | Image | Box | Status | Reading | Reviewer |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for row, box, reading in rows:
        fields = [f"{row['scroll']} / {row['winding']}", f"{row['column']} / {row['line']}", row["image"], box, row["status"], reading, row["reviewer"]]
        lines.append("| " + " | ".join(map(clean, fields)) + " |")
    with a.output.open("x", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
