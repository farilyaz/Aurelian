"""Propose disjoint crops from reviewed native masks, without looking at ink values."""

from pathlib import Path
import argparse, json, sys
import numpy as np
from prepare import sha, mesh_grid, open_level
from register import NATIVE, SPLITS, locate, checked_read
from project import SIDE


def choose(mesh, mask, approval, reg, prior, split, limit):
    if not reg["passed"] or approval.shape != mask.shape[1:] or mask.shape[0] != 28:
        raise ValueError("inputs")
    shape = np.array(approval.shape)
    sites = []
    rng = np.random.default_rng(91)
    # Only the review mask and supervision support enter crop choice.
    blocks = np.array(list(np.ndindex(*(shape // 128))))
    for r, c in rng.permutation(blocks):
        lo = np.array([r, c]) * 128
        a = checked_read(approval, lo, lo + 128)
        if np.count_nonzero(a) < 64:
            continue
        m = checked_read(mask, [14, *lo], [15, *(lo + 128)])[0]
        rc = np.argwhere((a > 0) & (m > 0))
        if len(rc) < 64:
            continue
        q = lo + rc[np.argmin(np.linalg.norm(rc - rc.mean(0), axis=1))]
        p, n, k = locate(mesh, [q], shape)
        if not k[0]:
            continue
        center = np.rint(p[0] + n[0] * reg["sign"] * (14 - reg["center"])).astype(int)
        if any(
            np.max(abs(center - old)) < (SIDE if other == split else 2 * SIDE)
            for old, other in prior
        ):
            continue
        prior.append((center, split))
        sites.append(q.tolist())
        if len(sites) >= limit:
            break
    if not sites:
        raise ValueError("no reviewed disjoint sites")
    return sites


def main():
    cli = argparse.ArgumentParser()
    for key in ("s3", "hf", "reports", "review"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--limit", type=int, default=32)
    args = cli.parse_args()
    if sys.platform != "linux":
        raise SystemExit("Remote Linux CPU only")
    if args.limit <= 0:
        cli.error("positive limit required")
    execute(args)


def execute(args):
    prior = []
    rows = {}
    for name in ["w044", "w041", "w035", "w039", "w040"]:
        entry = NATIVE[name]
        report = args.reports / (name + ".json")
        reg = json.loads(report.read_text())
        if reg["mesh"] not in entry["meshes"]:
            raise ValueError("unexpected mesh")
        mesh = mesh_grid(args.s3, reg["mesh"])
        mask = open_level(args.hf / Path(entry["supervision_mask"]).parent)
        approval = np.load(
            args.review / (name + ".npy"), mmap_mode="r", allow_pickle=False
        )
        sites = choose(mesh, mask, approval, reg, prior, SPLITS[name], args.limit)
        rows[name] = {"registration_sha256": sha(report), "sites": sites}
        print(name, len(sites))
    with (args.review / "sites.json").open("x") as out:
        json.dump(rows, out, indent=2)


if __name__ == "__main__":
    main()
