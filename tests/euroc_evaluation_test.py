"""Regression checks for coordinate conversion, metrics and honest coverage."""

import csv
import json
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation


SPEC = importlib.util.spec_from_file_location(
    "evaluate_euroc", Path(__file__).resolve().parents[1] / "scripts/evaluate_euroc.py")
EVALUATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVALUATOR)


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dataset = Path(self.temp.name)
        (self.dataset / "cam0").mkdir()
        (self.dataset / "state_groundtruth_estimate0").mkdir()
        self.times = 1403636579000000000 + np.arange(65, dtype=np.int64) * 50_000_000
        with (self.dataset / "cam0/data.csv").open("w") as stream:
            for stamp in self.times:
                stream.write(f"{stamp},{stamp}.png\n")
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = EVALUATOR.matrix(Rotation.from_euler("xyz", [12, -7, 25], degrees=True))
        extrinsic[:3, 3] = [.1, -.2, .03]
        (self.dataset / "cam0/sensor.yaml").write_text(
            "T_BS:\n  data: [" + ",".join(str(value) for value in extrinsic.flat) + "]\n")
        seconds = np.arange(65) * .05
        body_rotations = Rotation.from_euler("z", seconds * 20, degrees=True)
        body_positions = np.column_stack((seconds, seconds ** 2 * .1, np.zeros(65)))
        self.positions = body_positions + body_rotations.apply(extrinsic[:3, 3])
        self.rotations = EVALUATOR.matrix(body_rotations) @ extrinsic[:3, :3]
        with (self.dataset / "state_groundtruth_estimate0/data.csv").open("w") as stream:
            writer = csv.writer(stream)
            for stamp, p, q in zip(self.times, body_positions, body_rotations.as_quat()):
                writer.writerow([stamp, *p, q[3], *q[:3]])

    def trajectory(self, indices=None, positions=None, rotations=None, invalid=None):
        indices = range(65) if indices is None else indices
        positions = self.positions if positions is None else positions
        rotations = self.rotations if rotations is None else rotations
        path = self.dataset / "trajectory.csv"
        with path.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["timestamp_ns", "tx", "ty", "tz", "qx", "qy", "qz", "qw", "valid"])
            for i in indices:
                writer.writerow([self.times[i], *positions[i],
                                 *EVALUATOR.rotation_from_matrix(rotations[i]).as_quat(), int(i != invalid)])
        return path

    def test_input_rate_coverage(self):
        ids = range(0, len(self.times), 2)
        manifest = dict(image_rate_hz=10, frames=len(ids), completed=True)
        (self.dataset / "run.json").write_text(json.dumps(manifest))
        path = self.dataset / "image_selection.csv"
        with path.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "source_frame", "timestamp_ns"])
            writer.writerows((k, i, self.times[i]) for k, i in enumerate(ids))
        trajectory = self.trajectory(ids)
        result = EVALUATOR.evaluate(self.dataset, trajectory, adjacent_interval_ns=100_000_000)
        self.assertTrue(result["complete"])
        self.assertEqual(result["expected_frames"], len(ids))
        self.assertFalse(EVALUATOR.evaluate(
            self.dataset, self.trajectory(ids[:-1]), adjacent_interval_ns=100_000_000)["complete"])
        path.write_text(path.read_text().replace("1,2,", "1,3,"))
        with self.assertRaisesRegex(ValueError, "Incorrect input"):
            EVALUATOR.evaluate(self.dataset, trajectory, adjacent_interval_ns=100_000_000)

    def test_extrinsic_and_global_rigid_transform(self):
        alignment = EVALUATOR.matrix(Rotation.from_euler("xyz", [31, -16, 72], degrees=True))
        positions = self.positions @ alignment.T + [9, -5, 2]
        rotations = alignment @ self.rotations
        result = EVALUATOR.evaluate(self.dataset, self.trajectory(positions=positions, rotations=rotations))
        self.assertTrue(result["passed"])
        self.assertEqual(result["translation_rpe_m"]["samples"], 45)
        self.assertLess(result["translation_rpe_m"]["rmse"], 1e-12)
        self.assertLess(result["rotation_rpe_deg"]["rmse"], 1e-10)
        self.assertLess(result["ate_se3_m"]["rmse"], 1e-12)

    def test_fixed_one_second_and_rotation_units(self):
        stamps = np.arange(65, dtype=np.int64) * 50_000_000
        stationary = np.zeros((65, 3))
        identity = np.repeat(np.eye(3)[None], 65, axis=0)
        positions = stationary.copy()
        positions[:, 0] = np.arange(65) * .05 * .03
        rotations = EVALUATOR.matrix(Rotation.from_euler("z", np.arange(65) * .05 * 3, degrees=True))
        translation, rotation = EVALUATOR.relative_errors(stamps, positions, rotations, stationary, identity)
        np.testing.assert_allclose(translation, .03, atol=1e-12)
        np.testing.assert_allclose(rotation, 3, atol=1e-12)

    def test_missing_frame_cannot_pass(self):
        result = EVALUATOR.evaluate(self.dataset, self.trajectory(indices=[i for i in range(65) if i != 32]))
        self.assertFalse(result["complete"])
        self.assertFalse(result["passed"])

    def test_requested_prefix_has_its_own_coverage(self):
        prefix = self.trajectory(indices=range(40))
        self.assertFalse(EVALUATOR.evaluate(self.dataset, prefix)["complete"])
        self.assertTrue(EVALUATOR.evaluate(
            self.dataset, prefix, max_frames=40)["complete"])

    def test_invalid_pose_cannot_be_filtered_out(self):
        with self.assertRaisesRegex(ValueError, "Invalid trajectory"):
            EVALUATOR.evaluate(self.dataset, self.trajectory(invalid=32))

    def test_nan_is_rejected(self):
        positions = self.positions.copy()
        positions[32, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            EVALUATOR.evaluate(self.dataset, self.trajectory(positions=positions))

    def test_metric_scale_is_not_fitted(self):
        result = EVALUATOR.evaluate(self.dataset, self.trajectory(positions=self.positions * 1.5))
        self.assertFalse(result["passed"])
        self.assertGreater(result["translation_rpe_m"]["rmse"], .4)

    def test_monocular_recovers_scale_and_preserves_coverage_checks(self):
        result = EVALUATOR.evaluate(
            self.dataset, self.trajectory(positions=self.positions * 1.5), mono=True)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["scale"], 2 / 3)
        self.assertLess(result["ate_sim3_m"]["rmse"], 1e-12)
        result = EVALUATOR.evaluate(
            self.dataset, self.trajectory(indices=[i for i in range(65) if i != 32]),
            mono=True)
        self.assertFalse(result["passed"])

    def test_segmented_truth_excludes_missing_coverage(self):
        coverage = self.dataset / "state_groundtruth_estimate0/coverage.csv"
        coverage.write_text(f"start_ns,end_ns\n{self.times[0]},{self.times[24]}\n"
                            f"{self.times[35]},{self.times[-1]}\n")
        positions = self.positions.copy()
        positions[25:35] += 30
        result = EVALUATOR.evaluate(
            self.dataset, self.trajectory(positions=positions), mono=True)
        self.assertTrue(result["complete"])
        self.assertEqual(result["truth_covered_frames"], 55)
        self.assertEqual(result["translation_rpe_m"]["samples"], 15)
        self.assertLess(result["ate_sim3_m"]["rmse"], 1e-12)
        self.assertEqual(len(result["scale_by_reference_segment"]), 2)
        for segment in result["scale_by_reference_segment"]:
            self.assertAlmostEqual(segment["scale"], 1)

    def test_failed_final_optimization_cannot_pass(self):
        (self.dataset / "run.json").write_text('{"completed":false}')
        result = EVALUATOR.evaluate(self.dataset, self.trajectory())
        self.assertTrue(result["complete"])
        self.assertFalse(result["run_completed"])
        self.assertFalse(result["passed"])

    def test_tum_padding_cannot_corrupt_negative_positions(self):
        trajectory = self.trajectory()
        EVALUATOR.export_truth(self.dataset, trajectory, trajectory.with_suffix(".tum"))
        self.assertTrue(EVALUATOR.evaluate(self.dataset, trajectory)["passed"])
        tum = trajectory.with_suffix(".tum")
        # std::setfill('0') combined with Eigen coefficient alignment used to
        # produce tokens such as 0-0.017 in otherwise valid CSV trajectories.
        tum.write_text(tum.read_text().replace(" -", " 0-", 1))
        with self.assertRaises(ValueError):
            EVALUATOR.evaluate(self.dataset, trajectory)


if __name__ == "__main__":
    unittest.main()
