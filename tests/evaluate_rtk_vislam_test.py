#!/usr/bin/env python3
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_rtk_vislam as rtk


class ReferenceTest(unittest.TestCase):
    def test_reference_time_and_gaps(self):
        with tempfile.TemporaryDirectory() as name:
            source = Path(name) / "rtk_trj.txt"
            source.write_text("1769482784.000000001 0 0 0 0 0 0 1\n"
                              "1769482784.100000001 2 0 0 0 0 0 1\n"
                              "1769482784.300000001 3 0 0 0 0 0 1\n")
            stamps, positions = rtk.read_reference(source.parent)
            self.assertEqual(stamps[0], 1769482784000000001)
            query = stamps[0] + np.array([-1, 0, 50, 100, 150, 300, 301]) * 1_000_000
            valid, points = rtk.interpolate(stamps, positions, query, 150_000_000)
            np.testing.assert_array_equal(valid, [False, True, True, True, False, True, False])
            np.testing.assert_allclose(points[valid, 0], [0., 1., 2., 3.])
            source.write_text(source.read_text() * 2)
            with self.assertRaises(ValueError):
                rtk.read_reference(source)

    def test_rigid_alignment_and_relative_displacement(self):
        t = np.arange(50) * 100_000_000
        truth = np.column_stack((np.sin(t * 1e-9), np.cos(t * 1e-9), t * 1e-10))
        other = Rotation.from_euler("xyz", [np.pi, .1, -.5]).apply(truth) + [1., 2., 3.]
        scores, _ = rtk.measure(t, other, truth)
        self.assertLess(scores["ate_m"], 1.e-10)
        self.assertEqual(scores["pairs_2s"], 30)
        scores, _ = rtk.measure(t, other * 2, truth)
        self.assertGreater(scores["ate_m"], .5)
        self.assertAlmostEqual(scores["diagnostic_scale"], .5)
        self.assertGreater(scores["displacement_2s_m"], 1.)

    def test_stopped_vehicle_still_has_a_metric_score(self):
        t = np.arange(20) * 100000000
        stopped = np.zeros((20, 3))
        scores, _ = rtk.measure(t, stopped, stopped + 3.)
        self.assertAlmostEqual(scores["ate_m"], 0.)
        self.assertIsNone(scores["diagnostic_scale"])
        self.assertIsNone(scores["displacement_2s_m"])

    def test_shared_exposures_offset_and_antenna(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            t = np.arange(50) * 100_000_000 + 1_000_000_000
            rot = Rotation.from_euler("z", t * 1.e-9)
            lever = np.array([.2, .1, .3])
            xyz = np.column_stack((t * 1.e-9, np.sin(t * 1.e-9), np.zeros(len(t))))
            ref = root / "rtk_trj.txt"
            np.savetxt(ref, np.c_[(t + 40_000_000) * 1.e-9, xyz + rot.apply(lever), rot.as_quat()])
            for k, skip in enumerate([0, 2]):
                run = root / str(k)
                run.mkdir()
                def save(name, header, data):
                    with (run / name).open("w") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(header)
                        writer.writerows(data)
                suffix = ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]
                save("online_poses.csv", ["timestamp_ns"] + ["odom_from_body_" + v for v in suffix],
                     [[t[i], *xyz[i], *rot.as_quat()[i]] for i in range(skip, len(t))])
                save("vislam.csv", ["timestamp_ns", "offset_ns"],
                     [[stamp, 40000000] for stamp in t])
                if k:
                    (run / "run.json").write_text(json.dumps(dict(
                        frames=60, loop_model="off", metric_loop_accepted=0,
                        mono_map_matching=True, spatial_keyframes=False,
                        vi_final_policy="always", vi_final_executed=True)))
                    for label, scale in [("pre_batch_imu", 1.), ("trajectory_imu", 1.2),
                                         ("online_vi_global", .8)]:
                        save(label + ".csv", ["timestamp_ns"] + suffix,
                             [[t[i], *(xyz[i] * scale), *rot.as_quat()[i]]
                              for i in range(skip, len(t))])
            runs = [root / "0", root / "1"]
            result, _ = rtk.compare(ref, runs, lever=lever)
            self.assertEqual(result["shared_samples"], 48)
            self.assertLess(result["runs"]["0"]["odom"]["ate_m"], 1.e-9)
            self.assertGreater(rtk.compare(ref, runs)[0]["runs"]["0"]["odom"]["ate_m"], .01)
            off = result["runs"]["1"]
            self.assertEqual(off["loop_model"], "off")
            self.assertEqual(off["frames"], 60)
            self.assertTrue(off["mono_map_matching"])
            self.assertFalse(off["spatial_keyframes"])
            self.assertNotIn("spatial_keyframes", result["runs"]["0"])
            self.assertTrue(off["vi_final_executed"])
            self.assertLess(off["pre_batch"]["ate_m"], 1.e-9)
            self.assertGreater(off["batch_delta_m"], .1)
            self.assertAlmostEqual(off["odom"]["ate_minus_terminal_m"], -off["batch_delta_m"])
            self.assertAlmostEqual(off["odom"]["terminal_se3_rmse_m"], off["batch_delta_m"])
            # Equal deviations on opposite sides of the correct scale have
            # equal ATE, but the two trajectories still differ significantly.
            self.assertGreater(off["global"]["terminal_se3_rmse_m"], .4)
            self.assertLess(abs(off["global"]["ate_minus_terminal_m"]), .01)
            self.assertNotIn("terminal_se3_rmse_m", result["runs"]["0"]["odom"])
            self.assertNotIn("batch_delta_m", result["runs"]["0"])
            (runs[1] / "run.json").write_text('{"vi_final_executed": false}')
            skipped = rtk.compare(ref, runs, lever=lever)[0]["runs"]["1"]
            self.assertNotIn("terminal_se3_rmse_m", skipped["global"])


if __name__ == "__main__":
    unittest.main()
