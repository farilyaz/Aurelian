import unittest, tempfile, sys, subprocess
from pathlib import Path
import numpy as np
import tifffile
from papyrusdrift import keep
from assisted import propagate
from benchmark import compare

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from ridge import connected


class TestMesh(unittest.TestCase):
    def setUp(self):
        a, b = np.indices((21, 25))
        self.x = (np.stack([a, b, np.zeros_like(a)], -1) + 1) * 20.0

    def test_plane(self):
        self.assertTrue(keep(self.x).all())

    def test_barrier(self):
        self.x[:, 6] = np.nan
        self.assertFalse(keep(self.x)[:, :6].any())

    def test_missing(self):
        self.assertFalse(keep(self.x * np.nan).any())

    def test_jagged(self):
        p = np.zeros((3, 7, 9))
        p[0, np.arange(7), [3, 5, 3, 5, 3, 5, 3]] = 100
        p[1, np.arange(7), [5, 6, 7, 8, 7, 6, 5]] = 100
        p[2, :, 4] = 100
        p[2, 2] = 0
        np.testing.assert_array_equal(connected(p), [False, True, True])

    def test_marks(self):
        m = np.zeros(self.x.shape[:2])
        m[5, 4] = 1
        m[12, 16] = -1
        r = propagate(self.x, m)
        self.assertGreater(r[5, 4], 0.9)
        self.assertLess(r[12, 16], -0.9)
        self.x[:, 9] = np.nan
        m[12, 16] = 0
        self.assertTrue((propagate(self.x, m)[:, 10:] == 0).all())

    def test_budget(self):
        s = np.zeros(self.x.shape[:2])
        _, a, b = compare(self.x, s, 6)
        self.assertEqual(a[0], b[0])

    def test_unlabelled(self):
        from checkpoints import generate

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "review"
            rows = generate(self.x, out, 5)
            self.assertEqual(rows[0][:2], [10, 12])
            self.assertEqual(len(rows), 25)
            self.assertFalse(np.load(out / "review.npz")["marks"].any())

    def test_seed_uses_exact_coordinate(self):
        from trace_seed import seed_frame

        d = np.load("seed_replay/input1.npz")
        i, j = int(d["y"]), int(d["w"])
        p, n, u, gap = seed_frame(d["ref"], i, j)
        self.assertAlmostEqual(gap, -12.31, places=2)
        self.assertAlmostEqual(np.linalg.norm(n), 1, places=3)
        np.testing.assert_allclose(p, d["ref"][i, j], atol=1e-4)
        self.assertGreater(np.linalg.norm(p - d["p"]), 12)
        with self.assertRaises(ValueError):
            seed_frame(d["ref"], -1, j)
        self.x[8, 8] = -1
        with self.assertRaises(ValueError):
            seed_frame(self.x, 8, 8)

    def test_unanchored_cut(self):
        from review import export_review

        self.x[:, 8] = np.nan
        m = np.zeros(self.x.shape[:2], dtype="i1")
        m[9, 4] = 1
        m[9, 15] = -1
        with tempfile.TemporaryDirectory() as tmp:
            stats = export_review(Path(tmp), self.x, m, propagate(self.x, m), 0.25)
            self.assertGreater(stats["flagged"], 0)
            self.assertEqual(stats["flagged"], stats["flagged_without_keep"])

    def test_equal_effort(self):
        from placement import choose, compare

        x = np.load("benchmark/PHerc0211_1.npz")["X"]
        marks = choose(x)
        self.assertEqual(len({int(v.sum()) for v in marks.values()}), 1)
        self.assertTrue(all(v[80, 95] for v in marks.values()))
        self.assertTrue(all(np.isfinite(x[v]).all() for v in marks.values()))
        s = np.zeros(x.shape[:2])
        self.assertTrue(all(row[-2:] == [0, 0] for row in compare(x, s)))

    def test_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "preview"
            subprocess.run(
                [
                    sys.executable,
                    "papyrusdrift.py",
                    "stress/0306B_f0.npz",
                    out,
                    "--marks",
                    "example_marks.csv",
                    "--preview",
                    "--threshold",
                    ".25",
                ],
                check=True,
            )
            self.assertFalse((out / "x.tif").exists())
            self.assertEqual(np.load(out / "review.npz")["reject"].sum(), 1676)
            self.assertEqual(
                (out / "regions.csv").read_bytes(),
                Path("example_review/regions.csv").read_bytes(),
            )

    def test_tiff(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            np.savez(p / "x.npz", X=self.x)
            for src, dst in [("x.npz", "a"), ("a", "b")]:
                subprocess.run(
                    [sys.executable, "papyrusdrift.py", p / src, p / dst], check=True
                )
            for i, axis in enumerate("zyx"):
                np.testing.assert_array_equal(
                    tifffile.imread(p / "b" / (axis + ".tif")), self.x[..., i]
                )


if __name__ == "__main__":
    unittest.main()
