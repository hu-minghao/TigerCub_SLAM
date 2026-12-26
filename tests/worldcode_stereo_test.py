#!/usr/bin/env python3
"""Regression checks for the independent KB4 stereo input diagnostic."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_worldcode_stereo as diagnostic


class StereoCheck(unittest.TestCase):
    def setUp(self):
        self.c0 = np.eye(4)
        self.c1 = np.eye(4)
        self.c1[:3, 3] = [.05, 0, 0]
        self.rotation = Rotation.from_rotvec([.017, -.003, .002]).as_matrix()
        points = np.random.RandomState(19).uniform([-1.8, -1.2, .85], [1.8, 1.2, 4.5], (500, 3))
        self.left = points / np.linalg.norm(points, axis=1)[:, None]
        right = (points - self.c1[:3, 3]) @ self.rotation
        self.right = right / np.linalg.norm(right, axis=1)[:, None]
        self.tiles = np.arange(len(points)) % 24

    def evaluate(self, right=None, tiles=None, initial=None):
        return diagnostic.fit(self.left, self.right if right is None else right,
                              self.c0, self.c1 if initial is None else initial,
                              self.tiles if tiles is None else tiles, 275.)

    def test_held_out_rotation_and_unchanged_baseline(self):
        right = self.right.copy()
        right[::13] = right[::13][::-1]
        result, corrected = self.evaluate(right)
        self.assertTrue(result["accepted"], result)
        self.assertLess(result["median_after_px"], .02)
        np.testing.assert_allclose(corrected[:3, :3], self.rotation, atol=2.e-4)
        np.testing.assert_array_equal(corrected[:3, 3], self.c1[:3, 3])
        self.assertFalse(self.evaluate(initial=corrected)[0]["accepted"])

    def test_local_motion_cannot_validate_its_own_rotation(self):
        mixed = self.right.copy()
        held_out = (self.tiles % 6 + self.tiles // 6) % 2 == 1
        mixed[held_out] = mixed[held_out] @ self.rotation.T
        self.assertFalse(self.evaluate(mixed)[0]["accepted"])
        self.assertFalse(self.evaluate(tiles=self.tiles % 2)[0]["accepted"])
        self.assertFalse(self.evaluate(self.right @ self.rotation)[0]["accepted"])

    def test_fisheye_inversion_beyond_hemisphere(self):
        lens = {"intrinsics": [260., 260., 480., 384.],
                "distortion_coefficients": [.001, 0., 0., 0.]}
        theta = np.array([0., .5, 1.61, 1.72])
        x = 480. + 260.*theta*(1 + .001*theta**2)
        pixels = np.column_stack((x, np.full(len(x), 384.)))
        rays = diagnostic.unproject(lens, pixels)
        np.testing.assert_allclose(rays[:, 0], np.sin(theta), atol=1.e-7)
        np.testing.assert_allclose(rays[:, 2], np.cos(theta), atol=1.e-7)

    def test_first_exposure_motion_and_right_capture_time(self):
        with tempfile.TemporaryDirectory() as td:
            dataset = Path(td)
            (dataset/"cam1").mkdir()
            (dataset/"imu0").mkdir()
            imu = dataset/"imu0/data.csv"
            captures = dataset/"cam1/capture.csv"
            sensors = [{"intrinsics": [200., 200., 40., 10.],
                        "resolution": [80, 21], "row_delay": .0005}] * 2
            stamps = [10_000_000] * 2
            run = lambda: diagnostic.check_motion(dataset, sensors, stamps)
            imu.write_text("5000000,0,0,.01\n10000000,0,0,.01\n15000000,0,0,.01\n")
            self.assertAlmostEqual(run(), .01)
            captures.write_text("10000000,11000000\n")
            with self.assertRaisesRegex(ValueError, "coverage"):
                run()
            with imu.open("a") as stream:
                stream.write("20000000,0,0,1.2\n")
            with self.assertRaisesRegex(ValueError, "quickly"):
                run()
            captures.write_text("10000000,14000000\n")
            with self.assertRaisesRegex(ValueError, "differ"):
                run()

    def test_standalone_copy_never_overwrites_source_or_an_existing_tree(self):
        with tempfile.TemporaryDirectory() as td:
            source, dest = Path(td)/"raw", Path(td)/"checked"
            for cam in ("cam0", "cam1"):
                (source/cam/"data").mkdir(parents=True)
                (source/cam/"data.csv").write_text("1,0.png\n")
                (source/cam/"sensor.yaml").write_text(yaml.safe_dump(
                    {"T_BS": {"data": self.c1.ravel().tolist()}}))
            (source/"cam1/capture.csv").write_text("1,2\n")
            original = (source/"cam1/sensor.yaml").read_bytes()
            report, corrected = self.evaluate()
            with self.assertRaises(ValueError):
                diagnostic.export(source, dest, {"accepted": False}, corrected)
            self.assertFalse(dest.exists())
            diagnostic.export(source, dest, report, corrected)
            with self.assertRaises(FileExistsError):
                diagnostic.export(source, dest, report, corrected)
            self.assertEqual((source/"cam1/sensor.yaml").read_bytes(), original)
            self.assertEqual((dest/"cam1/capture.csv").read_text(), "1,2\n")
            copy = yaml.safe_load((dest/"cam1/sensor.yaml").read_text())
            np.testing.assert_allclose(copy["T_BS"]["data"], corrected.ravel())


if __name__ == "__main__":
    unittest.main()
