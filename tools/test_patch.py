import unittest
from types import SimpleNamespace
import numpy as np
from patch_restart import initialize


class PatchTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-2:3, -2:3]
        self.grid = 100.0 + 20 * np.stack([y, x, y * 0], axis=-1)
        self.t = SimpleNamespace(
            p=self.grid[2, 2].copy(),
            n=np.eye(3)[2],
            e=np.eye(3)[:2],
            X=np.full((10, 10, 3), np.nan),
            st=np.zeros((10, 10), int),
            GH=10,
            GW=10,
            V=None,
        )

    def run_patch(self, shift=0):
        def sampler(v, p, n, far):
            return p + shift * n, np.ones(len(p), bool), None

        return initialize(self.t, self.grid, 2, 2, sampler)

    def test_curved(self):
        self.grid[..., 2] += (np.arange(5) - 2) ** 2
        self.assertEqual(self.run_patch(), 25)
        np.testing.assert_array_equal(self.t.X[3:8, 3:8], self.grid)

    def test_missing_center(self):
        self.grid[2, 2] = -1
        self.assertEqual(self.run_patch(), 0)
        self.assertFalse(self.t.st.any())

    def test_gap(self):
        self.grid[1] = np.nan
        self.assertEqual(self.run_patch(), 15)
        self.assertFalse(self.t.st[3].any())

    def test_excessive_snap(self):
        self.assertEqual(self.run_patch(5), 0)

    def test_cli_fallback(self):
        import json
        from unittest.mock import patch
        from trace_seed import trace
        import rescue

        def grow(t, rounds, log):
            t.st[76:79, 90:100] = 1
            t.X[76:79, 90:100] = 100.0

        def sample(v, p, n, far):
            return p, np.ones(len(p), bool), None

        with (
            patch.object(
                rescue, "volume", return_value=SimpleNamespace(shape=(500,) * 3)
            ),
            patch.object(rescue, "start", return_value=False),
            patch.object(rescue, "grow", side_effect=grow),
            patch("front.snap", side_effect=sample),
            patch("front.USE_RIDGE", False),
        ):
            args = (self.grid, 2, 2, "mock", "volume", 10, False)
            self.assertTrue(json.loads(trace(*args)["metadata"])["failed"])
            meta = json.loads(trace(*args, patch_on_stall=True)["metadata"])
            self.assertTrue(meta["patch_accepted"])
            self.assertEqual(meta["patch_supported"], 25)
            self.assertFalse(meta["failed"])

    def test_wrong_scale(self):
        self.grid = 100 + (self.grid - 100) * 0.1
        self.assertEqual(self.run_patch(), 0)


if __name__ == "__main__":
    unittest.main()
