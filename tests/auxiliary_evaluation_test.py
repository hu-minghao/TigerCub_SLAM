"""Scale and relative pose scores must use identical restart boundaries."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_auxiliary as evaluate


class AuxiliaryEvaluation(unittest.TestCase):
    def test_camera_rotation_summary(self):
        active = dict(status="optimized", cam2_active="1", cam2_rx_rad=".003",
                      cam2_ry_rad="0", cam2_rz_rad="-.001")
        history = [active, dict(active, cam2_active="0"), dict(active, status="conditional")]
        stats = evaluate.camera_rotations(history, [active], 2, .001)
        self.assertEqual((stats["optimized"], stats["active"], stats["saturated"]), (2, 1, 1))
        self.assertAlmostEqual(stats["median_deg"][0], np.degrees(.003))
        self.assertTrue(stats["terminal_active"])
        self.assertEqual(stats["terminal_deg"], stats["median_deg"])
        empty = evaluate.camera_rotations(history[1:], [], 2, .001)
        self.assertEqual(empty, dict(optimized=1, active=0))

    def test_raw_camera_frame_and_tum_interpolation(self):
        stamps = np.array([10, 20], dtype=np.int64)*1_000_000_000
        body = np.array([[1., 2., 3., 0., 0., 0., 1.],
                         [3., 4., 5., 0., 0., np.sqrt(.5), np.sqrt(.5)]])
        transform = np.eye(4)
        transform[:3, 3] = [1., 0., 0.]
        transform[:3, :3] = evaluate.Rotation.from_euler("x", 30, degrees=True).as_matrix()
        camera = evaluate.camera_poses(body, transform)
        np.testing.assert_allclose(camera[:, :3], [[2., 2., 3.], [3., 5., 5.]])
        query = np.array([15_000_000_000])
        xyz, r = evaluate.camera_truth(query, stamps, camera)
        np.testing.assert_allclose(xyz, [[2.5, 3.5, 4.]])
        expected = evaluate.Rotation.from_euler("z", 45, degrees=True).as_matrix() @ transform[:3, :3]
        np.testing.assert_allclose(r[0], expected, atol=1.e-12)
        with self.assertRaises(ValueError):
            evaluate.camera_truth(query-6_000_000_000, stamps, camera)
        with self.assertRaises(ValueError):
            evaluate.camera_truth(query, stamps[::-1], camera)

    def test_repeated_directory_names_need_distinct_labels(self):
        runs = [Path("before/combined"), Path("after/combined")]
        for labels in (None, ["one"], ["one", "one"]):
            with self.assertRaises(ValueError):
                evaluate.evaluate(Path("."), runs, labels=labels)

    def test_common_windows(self):
        # A large coordinate jump at a restart must not count as motion.
        stamps = np.arange(10, dtype=np.int64) * 1_000_000_000
        truth = np.zeros((10, 3))
        truth[:, 0] = np.arange(10)
        poses = np.zeros((10, 7))
        poses[:, 0] = truth[:, 0] * .9
        poses[5:, 0] += 12.
        poses[:, -1] = 1.
        rotations = np.tile(np.eye(3), (10, 1, 1))
        scores = evaluate.metrics(stamps, poses, truth, rotations, stamps >= stamps[5])
        self.assertEqual(scores["pairs_2s"], 6)
        self.assertEqual(scores["moving_pairs"], 6)
        self.assertAlmostEqual(scores["rpe_2s_cm"], 20)
        self.assertAlmostEqual(scores["median_bias_pct"], -10)
        self.assertAlmostEqual(scores["rmse_pct"], 10)
        self.assertAlmostEqual(scores["iqr_pct"], 0)


if __name__ == "__main__":
    unittest.main()
