"""Point-only PHercParis4 pilot. Network entry point is restricted to remote Linux."""

import argparse, hashlib, itertools, json, sys
from pathlib import Path
from urllib.request import urlopen
import numpy as np

LABEL = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_paris4_3d_4.8um_gambiarra/paris4_ink_scribbles.vc3d.json"
SHA = "1bf04b8ebf457286c88e627b575a30f8bb35b3a5953874b52f70ffdd185b7be1"
VOL = "20260411134726"
URL = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/1/"
DESCRIPTOR_SHA = next(
    r["sha256"]
    for r in json.loads(Path(__file__).with_name("source-pins.json").read_text())[
        "metadata"
    ]
    if r["url"] == URL + ".zarray"
)
SHAPE = (37892, 16347, 16347)
SIDE = 96
CH = 128


class Points(dict):
    """Linked point components survive a spatial split only on one side."""

    def __init__(self):
        super().__init__()
        self.component = {}


def parse(doc):
    if (
        str(doc.get("vc_pointcollections_json_version")) != "1"
        or doc.get("vc_open_data_source_coordinate_level") != 0
        or doc.get("vc_open_data_source_coordinate_scale_factor") != 1
        or doc.get("vc_open_data_coordinate_space") != "PHercParis4/20260411134726@L0"
    ):
        raise ValueError("wrong coordinate space")
    if not isinstance(doc.get("collections"), dict):
        raise ValueError("keyed collections required")
    cols = list(doc["collections"].values())
    if sorted(c["name"] for c in cols) != ["ink", "noink"]:
        raise ValueError("expected ink and noink")
    pts = Points()
    links = []
    locations = set()
    for c in cols:
        if not isinstance(c.get("points"), dict) or len(c["points"]) < 4:
            raise ValueError("need four or more keyed points per class")
        for k, obj in c["points"].items():
            pid = int(k)
            v = obj.get("p") if isinstance(obj, dict) else None
            if (
                not isinstance(v, list)
                or len(v) != 3
                or any(type(t) not in (float, int) for t in v)
            ):
                raise ValueError("numeric XYZ required")
            xyz = np.array(v, dtype=float)
            if (
                pid <= 0
                or pid in pts
                or xyz.shape != (3,)
                or not np.isfinite(xyz).all()
            ):
                raise ValueError("bad point")
            if tuple(v) in locations:
                raise ValueError("duplicate level-0 point")
            locations.add(tuple(v))
            # Same 320-voxel context condition used in the official label parser.
            anchor = np.floor(xyz[::-1])
            if (anchor < 160).any() or (anchor + 160 > [75784, 32693, 32693]).any():
                raise ValueError("outside source context")
            if not isinstance(obj.get("links", []), list):
                raise ValueError("expected point links")
            for other in obj.get("links", []):
                if type(other) != int:
                    raise ValueError("non-integer link")
                links.append((pid, other))
            pts[pid] = ((xyz[::-1] - 0.5) / 2, int(c["name"] == "ink"))
    parent = {i: i for i in pts}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in links:
        if j not in parent:
            raise ValueError("unknown linked point")
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)
    pts.component = {i: root(i) for i in pts}
    return pts


def split_points(pts):
    # Quantiles of unlabeled spatial extent only. Drop a full crop around each boundary.
    a = np.stack([p for p, y in pts.values()])
    axis = int(np.argmax(np.ptp(a, axis=0)))
    cuts = np.quantile(a[:, axis], [0.65, 0.825])
    return axis, cuts


def plan(pts, scale=1):
    if scale not in (1, 2):
        raise ValueError("only 4.8 and pooled 9.6 microns supported")
    axis, cuts = split_points(pts)
    size = SIDE * scale
    bins = {}
    components = getattr(pts, "component", {i: i for i in pts})
    sides = {}
    for pid, (point, _) in pts.items():
        sides.setdefault(components[pid], set()).add(
            int(np.searchsorted(cuts, point[axis]))
        )
    linked_purge = 0
    for pid, (point, label) in sorted(pts.items()):
        pos = np.floor((point + 0.5) / scale).astype(int)
        if (pos < 0).any() or ((pos + 1) * scale > SHAPE).any():
            raise ValueError("outside CT")
        if len(sides[components[pid]]) > 1:
            linked_purge += 1
            continue
        o = tuple((pos // SIDE * SIDE).tolist())
        bins.setdefault(o, {}).setdefault(
            int(np.ravel_multi_index(pos - o, (SIDE,) * 3)), []
        ).append((pid, label))
    rows = []
    drop = 0
    conflicts = 0
    for o, sites in sorted(bins.items()):
        lo = o[axis] * scale
        hi = lo + size
        if ((np.array(o) + SIDE) * scale > SHAPE).any() or np.any(
            (lo < cuts + size / 2) & (hi > cuts - size / 2)
        ):
            drop += sum(map(len, sites.values()))
            continue
        split = ("train", "val", "test")[int(np.searchsorted(cuts, lo))]
        keep = {}
        for i, entries in sites.items():
            if len({y for _, y in entries}) > 1:
                conflicts += len(entries)
                continue
            keep[i] = entries
        if not keep:
            continue
        rows.append(
            dict(
                volume=VOL,
                segment="Paris4-" + split,
                split=split,
                origin_zyx=list(o),
                level1_origin_zyx=[v * scale for v in o],
                pool=scale,
                um=4.8 * scale,
                labels_sha256=SHA,
                bag_layout="center-first",
                component_ids=sorted(
                    {components[j] for entries in keep.values() for j, _ in entries}
                ),
                point_ids=[j for entries in keep.values() for j, _ in entries],
                sites={i: p[0][1] for i, p in keep.items()},
            )
        )
    return rows, dict(
        axis_zyx=axis,
        cuts_l1=cuts.tolist(),
        purged_points=drop,
        conflicting_points=conflicts,
        linked_purge=linked_purge,
        original_points=len(pts),
        retained_points=sum(len(r["point_ids"]) for r in rows),
        merged_same_label=sum(len(r["point_ids"]) - len(r["sites"]) for r in rows),
    )


def chunks(r):
    n = SIDE * r["pool"]
    return itertools.product(
        *(range(o // CH, (o + n - 1) // CH + 1) for o in r["level1_origin_zyx"])
    )


def inventory(rows):
    summary = {}
    for split in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == split]
        labels = [y for r in part for y in r["sites"].values()]
        summary[split] = dict(
            crops=len(part),
            ink=sum(labels),
            blank=len(labels) - sum(labels),
            ink_crops=sum(1 in r["sites"].values() for r in part),
            blank_crops=sum(0 in r["sites"].values() for r in part),
            components=len({i for r in part for i in r["component_ids"]}),
            prevalence=sum(labels) / max(1, len(labels)),
            near_face=int(
                sum(
                    min(*q, *(SIDE - 1 - v for v in q)) < 4
                    for r in part
                    for q in (np.unravel_index(i, (SIDE,) * 3) for i in r["sites"])
                )
            ),
            largest_crop_fraction=max((len(r["sites"]) for r in part), default=0)
            / max(1, len(labels)),
        )
    unique = len({c for r in rows for c in chunks(r)})
    return dict(
        splits=summary,
        chunks=unique,
        uncompressed_transfer_bytes=unique * CH**3,
        raw_output_bytes=len(rows) * SIDE**3,
    )


def extract(r, get):
    o = np.array(r["level1_origin_zyx"])
    size = SIDE * r["pool"]
    raw = np.empty((size,) * 3, "u1")
    for idx in chunks(r):
        q = np.array(idx) * CH
        start = np.maximum(o, q)
        end = np.minimum(o + size, q + CH)

        def region(base):
            return tuple(map(slice, start - base, end - base))

        raw[region(o)] = get(idx)[region(q)]
    if r["pool"] == 2:
        raw = np.rint(raw.reshape(SIDE, 2, SIDE, 2, SIDE, 2).mean((1, 3, 5))).astype(
            "u1"
        )
    if raw.std() < 1:
        raise ValueError("constant CT crop")
    a = [i for i, y in r["sites"].items() if y]
    b = [i for i, y in r["sites"].items() if not y]
    return dict(
        raw=raw,
        bags=np.array(a, dtype="i8").reshape(-1, 1),
        blank=np.array(b, dtype="i8"),
    )


def fetch(url, limit):
    if sys.platform != "linux":
        raise RuntimeError("remote Linux only")
    with urlopen(url, timeout=45) as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("unexpected object size")
    return data


def main(expected=(9627, 2929)):
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--pool", type=int, choices=[1, 2], default=1)
    cli.add_argument(
        "--max-gib", type=float, default=0, help="zero plans only, no CT chunks"
    )
    cli.add_argument(
        "--resume",
        action="store_true",
        help="verify and resume the identical output plan",
    )
    cli.add_argument(
        "--workers", type=int, default=1, choices=range(1, 33), metavar="1–32"
    )
    cli.add_argument("--window", type=int, choices=range(1, 129), metavar="1–128")
    args = cli.parse_args()
    if not np.isfinite(args.max_gib) or args.max_gib < 0:
        cli.error("invalid transfer limit")
    blob = fetch(LABEL, 1359340)
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("labels changed")
    pts = parse(json.loads(blob))
    if len(pts) != expected[0] or sum(y for _, y in pts.values()) != expected[1]:
        raise ValueError("unexpected labels")
    rows, meta = plan(pts, args.pool)
    info = inventory(rows) | meta
    from resume import size_plan, stage

    print(json.dumps(info | {"disk_plan": size_plan(info)}, indent=2), flush=True)
    if not args.max_gib:
        return
    if any(min(s["ink"], s["blank"]) < 1 for s in info["splits"].values()):
        raise ValueError("insufficient spatial separation or labels")
    if not args.resume and info["uncompressed_transfer_bytes"] > args.max_gib * 2**30:
        raise ValueError("transfer cap")
    descriptor = fetch(URL + ".zarray", 16384)
    if hashlib.sha256(descriptor).hexdigest() != DESCRIPTOR_SHA:
        raise ValueError("source description differs from pinned metadata")
    z = json.loads(descriptor)
    if (
        tuple(z["shape"]) != SHAPE
        or z["chunks"] != [CH] * 3
        or z["dtype"] != "|u1"
        or z["compressor"] is not None
        or z["filters"]
        or z["dimension_separator"] != "/"
        or z["order"] != "C"
    ):
        raise ValueError("CT format changed")
    stage(
        args.out,
        rows,
        info,
        args.pool,
        args.max_gib,
        args.resume,
        args.workers,
        args.window or 0,
    )


if __name__ == "__main__":
    import paris

    paris.main()
