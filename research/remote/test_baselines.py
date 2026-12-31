"""Offline synthetic controls. No network requests, scan data or GPU."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import baselines as b
import paris


def invented(base):
    rng = np.random.default_rng(731)
    rows = []
    for j, split in enumerate(("train", "train", "val", "test")):
        # Equal center brightness. Only the surroundings identify the class.
        raw = rng.integers(100, 150, size=(96,) * 3, dtype="u1")
        sites = []
        for i in range(32):
            z, y, x = 15 + 20 * (i // 16), 15 + 20 * (i // 4 % 4), 15 + 20 * (i % 4)
            raw[z - 2 : z + 3, y - 2 : y + 3, x - 2 : x + 3] = 40 if i < 8 else 210
            raw[z, y, x] = 128
            sites.append(np.ravel_multi_index((z, y, x), raw.shape))
        f = base / f"{j}.npz"
        np.savez_compressed(
            f,
            raw=raw,
            bags=np.array(sites[:8], dtype="i8")[:, None],
            blank=np.array(sites[8:], dtype="i8"),
        )
        o = [j * 288, 0, 0]
        rows.append(
            dict(
                volume=paris.VOL,
                pool=1,
                um=4.8,
                origin_zyx=o,
                level1_origin_zyx=o,
                split=split,
                segment=f"Paris4-{split}",
                labels_sha256=paris.SHA,
                point_ids=list(range(j * 32 + 1, j * 32 + 33)),
                bag_layout="center-first",
                file=f.name,
                sha256=b.fingerprint(f.read_bytes()),
                positives=8,
                blanks=24,
            )
        )
    m = base / "manifest.jsonl"
    m.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return m, rows


class Checks(unittest.TestCase):
    def test_fit_freeze(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            m, rows = invented(base)
            freeze = base / "lock.json"
            # The test cube is intentionally absent during validation.
            hold = base / rows[-1]["file"]
            hold.rename(base / "sealed")
            with self.assertRaisesRegex(ValueError, "previously frozen"):
                b.evaluate(m, "test")
            with patch.object(b, "fit", wraps=b.fit) as fit:
                report = b.evaluate(m, freeze=freeze)
                self.assertEqual(len(fit.call_args.args[1]), 64)
            scores = report["val"]["metrics"]
            self.assertEqual(scores["intensity"]["ap"], 0.25)
            self.assertEqual(scores["train_prior"]["ap"], 0.25)
            self.assertEqual(scores["texture_trees"]["ap"], 1.0)
            self.assertEqual(scores["texture_lr"]["ap"], 1.0)
            with self.assertRaises(FileExistsError):
                b.evaluate(m, freeze=freeze)
            bad = base / "bad.json"
            saved = json.loads(freeze.read_text())
            saved["val"]["counts"]["sites"] += 1
            bad.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "validation replay"):
                b.evaluate(m, "test", bad)
            tamper = base / "tamper.jsonl"
            tamper.write_text(m.read_text().replace('"pool": 1', '"pool": 2'))
            with self.assertRaisesRegex(ValueError, "freeze mismatch"):
                b.evaluate(tamper, "test", freeze)
            (base / "sealed").rename(hold)
            result = b.evaluate(m, "test", freeze)
            self.assertEqual(result["test"]["counts"]["sites"], 32)
            self.assertEqual(result["test"]["metrics"]["texture_trees"]["ap"], 1.0)
            hold.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "digest"):
                b.evaluate(m, "test", freeze)

    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            _, r = invented(base)
            for change in [
                dict(file=r[0]["file"]),
                dict(sha256=r[0]["sha256"]),
                dict(point_ids=[201, 201]),
                dict(origin_zyx=[96, 0, 0], level1_origin_zyx=[96, 0, 0]),
            ]:
                with self.assertRaises(ValueError):
                    b.audit(r[:2] + [r[2] | change] + r[3:], base)
            x = torch.zeros((1, 1, 96, 96, 96), dtype=torch.uint8)
            for n in [0, -1, 96**3, 9]:
                a = torch.arange(8)[:, None]
                neg = torch.arange(8, 32)
                neg[0] = n
                with (
                    patch.object(b, "sample", return_value=(x, a, neg)),
                    self.assertRaisesRegex(ValueError, "site"),
                ):
                    b.data(r, base, "val", set())
            with self.assertRaisesRegex(ValueError, "duplicate raw cube"):
                b.data(r[:1] * 2, base, "train", set())

    def test_rotation(self):
        raw = np.random.default_rng(7).integers(0, 256, (17,) * 3, dtype="u1")
        sites = np.array([0, 1, 25, 157, 2390, raw.size - 1])
        idx = np.rot90(np.arange(raw.size).reshape(raw.shape), axes=(0, 2)).ravel()
        np.testing.assert_allclose(
            b.features(raw, sites),
            b.features(np.rot90(raw, axes=(0, 2)), np.argsort(idx)[sites]),
            atol=1e-12,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
