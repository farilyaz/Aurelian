"""Invented source/target records and untrained weights. CPU only."""

import tempfile, json
from pathlib import Path
import numpy as np, torch
from register import NATIVE
from resume import digest
from train_ink import InkNet
from transfer_ink import evaluate
import paris


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        src = d / "source"
        target = d / "target"
        lock = d / "lock"
        model = d / "net.pt"
        a, b = [], []
        for i, (split, name) in enumerate([("train", "w035"), ("val", "w041")]):
            a.append(
                dict(
                    volume=paris.VOL,
                    segment="Paris4-" + split,
                    split=split,
                    pool=2,
                    um=9.6,
                    labels_sha256=paris.SHA,
                    point_ids=[i + 1],
                    origin_zyx=[288 * i, 0, 0],
                    level1_origin_zyx=[576 * i, 0, 0],
                )
            )
            report = d / (name + ".json")
            key = NATIVE[name]["meshes"][0]
            report.write_text(json.dumps(dict(passed=True, mesh=key)))
            path = d / (name + ".npz")
            np.savez(
                path,
                raw=np.random.default_rng(i).integers(0, 256, (96,) * 3, dtype="u1"),
                bags=np.array([[320, 319, 321]]),
                blank=np.array([501]),
            )
            b.append(
                dict(
                    volume="20250728140407",
                    segment=name,
                    split=split,
                    mesh=key,
                    bag_layout="center-first",
                    registration_checked=True,
                    origin_zyx=[i * 256, 0, 0],
                    file=path.name,
                    sha256=digest(path.read_bytes()),
                    registration_sha256=digest(report.read_bytes()),
                )
            )
        src.write_text("\n".join(map(json.dumps, a)))
        target.write_text("\n".join(map(json.dumps, b)))
        tag = digest(src.read_bytes())
        torch.save(
            dict(manifest_sha256=tag, model=InkNet().state_dict(), mode="center"), model
        )
        lock.write_text(
            json.dumps(
                dict(
                    selected="center",
                    split="val",
                    identity=[
                        tag,
                        digest(model.read_bytes()),
                        None,
                        None,
                        None,
                        None,
                        digest(Path(__file__).with_name("ink.py").read_bytes()),
                    ],
                    cuts={"center": 0.41},
                )
            )
        )
        result = evaluate(src, lock, model, target)
        assert result["cut"] == 0.41 and result["pooled"]["ink"] == 2
        report.write_text("{}")
        try:
            evaluate(src, lock, model, target)
        except ValueError:
            pass
        else:
            raise AssertionError("changed registration accepted")
        print("synthetic frozen cross-object test passed")


if __name__ == "__main__":
    main()
