"""No network. Validation failures, partial cache repair and split integrity."""

import tempfile, unittest, json, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np, torch
from test_paris import fake_doc
import paris, resume, ready
from train_ink import validate
from copy import deepcopy


class Tests(unittest.TestCase):
    def test_parser(self):
        for v in (
            [True, 300, 400],
            ["200", 300, 400],
            [150, 300, 400],
            [300, 300, 75625],
            [300, np.nan, 300],
        ):
            doc = fake_doc()
            doc["collections"]["1"]["points"]["2"]["p"] = v
            with self.assertRaises(ValueError):
                paris.parse(doc)
        doc = fake_doc()
        p = doc["collections"]["1"]["points"]
        p["2"]["p"] = p["4"]["p"]
        with self.assertRaises(ValueError):
            paris.parse(doc)
        doc = fake_doc()
        doc["collections"]["1"]["points"]["2"]["links"] = [36]
        rows, info = paris.plan(paris.parse(doc))
        self.assertEqual(info["linked_purge"], 2)
        self.assertFalse({2, 36} & {i for r in rows for i in r["point_ids"]})
        bad = deepcopy(rows)
        bad[-1]["component_ids"] = bad[0]["component_ids"]
        with self.assertRaises(ValueError):
            validate(bad)
        bad = deepcopy(rows)
        bad[0]["point_ids"] *= 2
        with self.assertRaises(ValueError):
            validate(bad)
        if sys.platform != "linux":
            with self.assertRaises(RuntimeError):
                paris.fetch(paris.LABEL, 42)

    def test_parallel_staging_matches_serial(self):
        rows, info = paris.plan(paris.parse(fake_doc()))
        rows = [
            next(row for row in rows if row["split"] == split)
            for split in ("train", "val", "test")
        ]
        info.update(original_points=6, retained_points=6, purged_points=0)
        info.update(paris.inventory(rows))

        def fixture(url, limit):
            seed = sum((i + 1) * ord(c) for i, c in enumerate(url))
            return np.random.default_rng(seed).bytes(limit)

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(paris, "fetch", fixture),
        ):
            root = Path(temp)
            serial = root / "serial"
            parallel = root / "parallel"
            windowed = root / "windowed"
            resume.stage(serial, rows, info, 1, 1)
            resume.stage(parallel, rows, info, 1, 1, workers=4)
            resume.stage(windowed, rows, info, 1, 1, workers=4, window=1)
            manifest = "manifest.jsonl"
            self.assertEqual(
                (serial / manifest).read_bytes(), (parallel / manifest).read_bytes()
            )
            self.assertEqual(ready.audit(parallel / manifest)["rows"], 3)
            self.assertEqual(
                (serial / manifest).read_bytes(), (windowed / manifest).read_bytes()
            )

    def test_resume(self):
        pts = paris.parse(fake_doc())
        rows, m = paris.plan(pts)
        # Use a subset of three disjoint synthetic cubes, with all metadata reconciled.
        rows = [
            next(r for r in rows if r["split"] == split)
            for split in ("train", "val", "test")
        ]
        m.update(original_points=6, retained_points=6, purged_points=0)
        info = paris.inventory(rows) | m
        calls = []

        def fetch(url, limit):
            calls.append(url)
            if len(calls) == 10:
                raise TimeoutError("simulated remote interruption")
            return np.random.default_rng(
                sum((j + 1) * ord(c) for j, c in enumerate(url))
            ).bytes(limit)

        with tempfile.TemporaryDirectory() as temp, patch.object(paris, "fetch", fetch):
            out = Path(temp) / "staging"

            def run(res=True, cap=1):
                resume.stage(out, rows, info, 1, cap, res)

            with self.assertRaises(TimeoutError):
                run(False)
            self.assertFalse((out / "manifest.jsonl").exists())
            self.assertTrue((out / "cube-000000.npz").exists())
            with self.assertRaises(ValueError):
                run(True, 0.0001)
            self.assertEqual(len(calls), 10)
            with self.assertRaises(ValueError):
                resume.stage(out, rows, info, 2, 1, True)
            run()
            self.assertEqual(len(calls), info["chunks"] + 1)
            manifest = out / "manifest.jsonl"
            original = manifest.read_bytes()
            self.assertEqual(ready.audit(manifest)["rows"], 3)
            before = len(calls)
            run()
            self.assertEqual(len(calls), before)
            (out / "cube-000000.npz").write_bytes(b"bad")
            idx = next(paris.chunks(rows[0]))
            (out / "chunks" / "-".join(map(str, idx))).write_bytes(bytes(128**3))
            with self.assertRaises(ValueError):
                ready.audit(manifest)
            run()
            self.assertEqual(len(calls), before + 1)
            self.assertEqual(original, manifest.read_bytes())
            tampered = list(map(json.loads, original.splitlines()))
            tampered[-1]["point_ids"] = [1123, 1124]
            manifest.write_text("\n".join(map(json.dumps, tampered)))
            with self.assertRaises(ValueError):
                ready.audit(manifest)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
