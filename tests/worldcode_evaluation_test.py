"""WorldCode VI checks for scale, startup, publication coverage and timing."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_worldcode as wc
import check_worldcode_timing as timing


class TimingTest(unittest.TestCase):
    def test_delay_sign_and_extrinsic_basis(self):
        imu_t = np.arange(1001) * .005
        gyro = np.stack([np.sin(imu_t*3), np.cos(imu_t*4), np.cos(imu_t*2)], axis=1)
        q = Rotation.identity()
        poses = [q.as_quat()]
        for step in Rotation.from_rotvec((gyro[1:] + gyro[:-1]) * .0025):
            q = q * step
            poses.append(q.as_quat())
        ids = np.arange(20, 980, 10)
        times = imu_t[ids] + .015
        bc = Rotation.from_euler("xyz", [.5, .8, -.1])
        perturbation = np.array([.01, -.02, .005])
        camera = Rotation.from_quat(np.array(poses)[ids]) * Rotation.from_rotvec(perturbation) * bc
        valid = np.ones(len(times), dtype=bool)
        result = timing.fit(times, camera, valid, imu_t, gyro, bc)
        self.assertAlmostEqual(result["imu_minus_camera_ms"], -15., places=3)
        np.testing.assert_allclose(result["body_rotation_correction_deg"],
                                   np.rad2deg(perturbation), atol=1.e-4)
        with self.assertRaisesRegex(ValueError, "Too few"):
            timing.fit(times, Rotation.identity(len(times)), valid, imu_t, gyro, bc)


class WorldCodeEvaluationTest(unittest.TestCase):
    def write(self, filename, fields, rows):
        with (self.root / filename).open("w") as f:
            writer = csv.writer(f)
            if fields:
                writer.writerow(fields.split())
            writer.writerows(rows)

    def poses(self, online=True, start=5, scale=1):
        filename = "online_poses.csv" if online else "trajectory_imu.csv"
        prefix = "odom_from_body_" if online else ""
        fields = " ".join(prefix + k for k in "tx ty tz qx qy qz qw".split())
        indices = range(start, 65) if online else [0, *range(3, 65)]
        self.write(filename, "timestamp_ns " + fields,
                   ((self.t[i], scale * i * .02, .0001*i*i, 0, 0, 0, 0, 1) for i in indices))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "cam0").mkdir()
        (self.root / "state_groundtruth_estimate0").mkdir()
        self.t = [10**18 + 50_000_000*i for i in range(65)]
        self.write("cam0/data.csv", "", ((t, "frame.png") for t in self.t))
        self.write("state_groundtruth_estimate0/data.csv", "",
                   ((t, .02*i, .0001*i*i, 0, 1, 0, 0, 0) for i, t in enumerate(self.t)))
        manifest = dict(completed=True, online_vislam=True, metric_scale=True,
                        gravity_aligned=True, inertial_ba=True, mode="monocular", frames=65)
        (self.root / "run.json").write_text(json.dumps(manifest))
        (self.root / "monocular_initialization.json").write_text('{"second_frame": 3}')
        self.write("vislam.csv", "timestamp_ns status", [(self.t[5], "initialized")])
        self.write("imu_odometry.csv", "timestamp_ns last_update_ns segment",
                   [(self.t[5], self.t[5], 1)])
        self.write("frontend_stages.csv", "frame frontend_total_ms",
                   ((i, 25) for i in range(4, 65)))
        self.write("frontend_timeline.csv",
                   "frame before_frame_ms frame_start_ms image_ready_ms published_ms next_ready_ms",
                   ((i, i*50, i*50, i*50, i*50+25, i*50+50) for i in range(4, 65)))
        self.poses()
        self.poses(online=False)

    def test_bootstrap_and_first_pose(self):
        result = wc.evaluate(self.root, self.root)
        self.assertTrue(result["online"]["passed"] and result["final"]["passed"])
        self.assertEqual(result["online"]["pairs"], 20)
        self.assertEqual(result["final"]["output"], 63)
        self.assertEqual(result["frontend"]["timed"], 61)
        path = self.root / "online_poses.csv"
        path.write_text(path.read_text().replace("odom_from_body_", "map_from_body_"))
        self.assertTrue(wc.evaluate(self.root, self.root, "map")["online"]["passed"])
        self.poses(start=6)
        self.assertFalse(wc.evaluate(self.root, self.root)["online"]["complete"])

    def test_startup_vi_requires_visual_and_imu_evidence(self):
        init = {"anchor_frame": 2, "second_frame": 5, "verified_history": 1}
        (self.root / "monocular_initialization.json").write_text(json.dumps(init))
        self.write("trajectory_imu.csv", "timestamp_ns tx ty tz qx qy qz qw valid status",
                   [(t, i*.02, .0001*i*i, 0, 0, 0, 0, 1, 1,
                     "mono_backfilled" if i in (0, 1, 3) else "tracking")
                    for i, t in enumerate(self.t)])
        header = "frame timestamp_ns status observations imu_edges pixels initial_cost final_cost"
        rows = [(i, self.t[i], "mono_backfilled", 31, 2, 62, 20., 3.) for i in (3, 1, 0)]
        self.write("startup_recovery.csv", header, rows)
        result = wc.evaluate(self.root, self.root)
        self.assertTrue(result["final"]["complete"])
        self.assertEqual(result["backfilled"], 3)
        self.assertEqual(result["online"]["output"], 60)
        self.write("startup_recovery.csv", header, [rows[0], rows[-1]])
        with self.assertRaisesRegex(ValueError, "Disconnected"):
            wc.evaluate(self.root, self.root)
        self.write("startup_recovery.csv", header, [(*rows[0][:4], 0, 62, 20., 3.)])
        with self.assertRaisesRegex(ValueError, "Invalid startup"):
            wc.evaluate(self.root, self.root)
        self.write("startup_recovery.csv", header, rows[:2])
        with self.assertRaisesRegex(ValueError, "terminal trajectory differ"):
            wc.evaluate(self.root, self.root)

    def test_scale_error_is_not_aligned_away(self):
        self.poses(scale=1.1)
        result = wc.evaluate(self.root, self.root)
        self.assertGreater(result["online"]["rpe_2s_cm"], 7.9)
        self.assertFalse(result["online"]["passed"])
        self.assertTrue(result["final"]["passed"])

    def test_frontend_trial_requires_explicit_online_only(self):
        path = self.root / "run.json"
        manifest = json.loads(path.read_text())
        manifest["inertial_ba"] = False
        path.write_text(json.dumps(manifest))
        (self.root / "trajectory_imu.csv").unlink()
        with self.assertRaisesRegex(ValueError, "terminal optimization"):
            wc.evaluate(self.root, self.root)
        result = wc.evaluate(self.root, self.root, online_only=True)
        self.assertNotIn("final", result)
        self.assertTrue(result["online"]["passed"])
        self.poses(start=6)
        self.assertFalse(wc.evaluate(self.root, self.root, online_only=True)["online"]["passed"])


if __name__ == "__main__":
    unittest.main()
