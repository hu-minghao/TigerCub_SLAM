"""The mocap sweep must count failed runs and distinguish gaps from short coasts."""
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_worldcode_mocap as batch
import report_worldcode_mocap as report


class MocapTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_csv(self, name, fields, rows):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields.split())
            writer.writerows(rows)

    def test_actual_intervals_exclude_missing_exposures_and_restarts(self):
        times = [0, 33000000, 100000000, 133000000, 200000000, 233000000]
        self.assertEqual(report.coverage_ns(times, set(times)), (233000000, 233000000))
        # Drop the missing pose's two adjacent intervals and a restart after frame 3.
        self.assertEqual(report.coverage_ns(times, set(times) - {times[2]}, [150000000]),
                         (66000000, 33000000))
        self.assertEqual(report.coverage_ns(times, set()), (0, 0))
        with self.assertRaisesRegex(ValueError, "unselected"):
            report.coverage_ns(times, {5})

    def test_episode_summary_keeps_hands_and_dates_separate(self):
        name = "worldcode_A_2026-10-28-12-14-19_0"
        self.write_csv("index.csv", "id name duration_s lh rh",
                       [(1, name, 4, "ll", "rl"),
                        (2, name.replace("10-28", "10-30"), 3, "ll", "rl")])
        case = dict(id=1, hand="lh", mode="mono", selected=10, online_frames=3,
                    final_output=7, continuous=True, completed=True, online_pairs=1,
                    final_pairs=2, online_complete=True, final_complete=True,
                    online_ate_cm=1., online_rpe_2s_cm=1., final_ate_cm=1.,
                    final_rpe_2s_cm=1.5)
        (self.root / "001_lh_mono.metrics.json").write_text(json.dumps(case))
        case.update(mode="stereo", completed=False, continuous=False, final_output=0)
        (self.root / "001_lh_stereo.metrics.json").write_text(json.dumps(case))
        cases = report.snapshot(self.root)
        seq = list(report.by_sequence(cases))
        self.assertEqual([r["date"] for r in seq], ["2026-10-28", "2026-10-30"])
        self.assertEqual(seq[0]["lh_success_pct"], 50)
        self.assertIsNone(seq[0]["rh_success_pct"])
        self.assertIsNone(seq[0]["all_success"])
        self.assertEqual(seq[0]["final_coverage_pct"], 35.)
        self.assertEqual(report.summary(cases)["scored"], 1)
        self.assertEqual(report.summary(cases)["all_pass"], 0)
        self.assertEqual(report.summary(cases)["pending"], 6)

    def test_index_preserves_order_and_matches_central_camera(self):
        names = ["worldcode_B_2026-10-30-11-34-21", "worldcode_A_2026-10-28-15-15-12"]
        (self.root / "main_mocap.txt").write_text("\n".join(names))
        (self.root / "dataset.yaml").write_text(
            "sets: {main_mocap: 2}\ngt_roots: {source1: gt}\n")
        self.write_csv("source_manifest.csv", "worldcode_name source storage_url",
                       [(n, "source1", f"oss://bucket/{n}/") for n in names[::-1]])
        rows = []
        for n in names:
            for cam in ("ll", "rl"):
                path = f"Data-1/{cam}/{n}.tum"
                (self.root / "gt" / path).parent.mkdir(parents=True, exist_ok=True)
                (self.root / "gt" / path).write_text("GT")
                rows.append((n, f"camera-rtsp-{cam}-hand", path.replace("Data-1", "Data 1")))
        self.write_csv("gt_index.csv", "worldcode_name camera gt_relative_path", rows)
        items = batch.index(self.root)
        self.assertEqual([i["name"] for i in items], names)
        self.assertEqual([i["id"] for i in items], [1, 2])
        self.assertEqual(Path(items[0]["lh"]).parent.name, "ll")
        self.assertEqual(Path(items[0]["rh"]).parent.name, "rl")
        self.write_csv("gt_index.csv", "worldcode_name camera gt_relative_path", rows[:-1])
        with self.assertRaisesRegex(ValueError, "rl-hand"):
            batch.index(self.root)

    def test_gt_holes_are_not_interpolated(self):
        self.write_csv("state_groundtruth_estimate0/data.csv", "#timestamp x",
                       [(v * 1_000_000, 0) for v in (0, 10, 110, 120)])
        self.assertEqual(batch.truth_intervals(self.root), 1)
        path = self.root / "state_groundtruth_estimate0/coverage.csv"
        with path.open() as stream:
            intervals = list(csv.DictReader(stream))
        self.assertEqual([int(i["end_ns"]) for i in intervals], [10_000_000, 120_000_000])

    def test_completion_is_independent_of_motion_capture_and_restarts(self):
        self.write_csv("image_selection.csv", "frame timestamp_ns", enumerate([10, 20, 30, 40]))
        self.write_csv("progress.csv", "timestamp_ns status valid",
                       [(10, "initializing", 1), (20, "tracking", 1), (30, "imu_bridge", 1),
                        (40, "tracking", 1)])
        self.write_csv("vislam.csv", "timestamp_ns status",
                       [(20, "initialized"), (30, "imu_bridge"), (40, "fused")])
        self.write_csv("online_poses.csv", "timestamp_ns session_id", [(20, 1), (30, 1), (40, 1)])
        self.write_csv("imu_odometry.csv", "last_update_ns segment", [(20, 1), (40, 1)])
        self.assertFalse(batch.continuity(self.root)["continuous"])
        (self.root / "run.json").write_text(json.dumps({"completed": True}))
        stats = batch.continuity(self.root)
        self.assertTrue(stats["continuous"])
        self.assertEqual(stats["imu_bridge"], 1)
        self.assertFalse(stats["visual_continuous"])
        self.assertEqual(stats["visual_missing_frames"], 1)
        self.assertEqual(stats["online_frames"], 3)
        self.write_csv("imu_odometry.csv", "last_update_ns segment", [(20, 1), (40, 2)])
        self.assertFalse(batch.continuity(self.root)["continuous"])
        self.write_csv("imu_odometry.csv", "last_update_ns segment", [(20, 1), (40, 1)])
        self.write_csv("online_poses.csv", "timestamp_ns session_id", [(20, 1), (40, 1)])
        self.assertFalse(batch.continuity(self.root)["continuous"])

    def test_first_output_includes_verification_exposures_but_not_prefetch(self):
        self.write_csv("image_selection.csv", "frame timestamp_ns",
                       enumerate((0, 1000000000, 2000000000)))
        self.write_csv("vislam.csv", "timestamp_ns status", [(1000000000, "initialized")])
        self.write_csv("online_poses.csv", "timestamp_ns session_id", [(1000000000, 1)])
        self.write_csv("frontend_timeline.csv", "timestamp_ns published_steady_ns",
                       [(0, 500), (1000000000, 1500000010)])
        seed = self.root / "monocular_initialization.json"
        self.assertIsNone(batch.continuity(self.root)["first_input_s"])
        for latest in (0, 2):
            seed.write_text(json.dumps(dict(last_requested_frame=latest, seed_start_steady_ns=10)))
            result = batch.continuity(self.root)
            self.assertEqual(result["first_s"], 1.)
            self.assertEqual(result["first_input_s"], max(latest, 1.))
            self.assertEqual(result["first_online_wall_s"], 1.5)
        self.write_csv("online_poses.csv", "timestamp_ns session_id", [(2000000000, 1)])
        result = batch.continuity(self.root)
        self.assertEqual(result["initialized_s"], 1.)
        self.assertEqual(result["first_s"], 2.)
        self.assertIsNone(result["first_online_wall_s"])
        self.write_csv("online_poses.csv", "timestamp_ns session_id", [])
        self.assertIsNone(batch.continuity(self.root)["first_s"])

    def test_temporal_recovery_requires_last_visual_update(self):
        self.write_csv("image_selection.csv", "frame timestamp_ns", [(0, 10), (1, 20)])
        self.write_csv("vislam.csv", "timestamp_ns status", [(10, "initialized"), (20, "fused")])
        self.write_csv("online_poses.csv", "timestamp_ns session_id", [(10, 1), (20, 1)])
        self.write_csv("imu_odometry.csv", "last_update_ns segment", [(10, 2), (20, 2)])
        (self.root / "run.json").write_text('{"completed": true}')
        for status in ("lost", "imu_bridge", "imu_supported", "relocalized", "temporal_recovery"):
            self.write_csv("progress.csv", "timestamp_ns status valid",
                           [(10, "tracking", 1), (20, status, 1)])
            self.assertEqual(batch.continuity(self.root)["continuous"], status == "temporal_recovery")

    def test_terminal_state_and_internal_reset_are_separate_from_output_continuity(self):
        self.write_csv("image_selection.csv", "frame timestamp_ns", enumerate((10, 20, 30)))
        self.write_csv("progress.csv", "timestamp_ns status valid",
                       [(t, "tracking", 1) for t in (10, 20, 30)])
        self.write_csv("vislam.csv", "timestamp_ns status states",
                       [(10, "initialized", 3), (20, "visual_rejected", 0), (30, "fused", 2)])
        self.write_csv("online_poses.csv", "timestamp_ns session_id", [(10, 1), (20, 1), (30, 1)])
        self.write_csv("imu_odometry.csv", "last_update_ns segment", [(10, 1), (30, 1)])
        self.write_csv("inertial_states.csv", "timestamp_ns", [(10,), (30,)])
        self.write_csv("multiview.csv", "stage states pixels solve_s accepted_steps initial_cost final_cost",
                       [("metric", 1, 20, .1, 2, 100, 10),
                        ("refinement", 1, 34, .3, 4, 14, 7)])
        (self.root / "run.json").write_text(
            '{"completed":true,"inertial_ba":true,"inertial_solver":"multiview"}')
        result = batch.continuity(self.root)
        self.assertTrue(result["continuous"])
        self.assertEqual(result["local_resets"], 1)
        self.assertEqual(result["terminal_states"], 2)
        self.assertEqual(result["terminal_joint_states"], 1)
        self.assertEqual(result["terminal_joint_pixels"], 34)
        self.assertTrue(result["terminal_refined"])
        self.assertEqual(result["terminal_accepted_steps"], 4)
        self.assertTrue(result["terminal_cost_decreased"])
        self.assertTrue(result["visual_continuous"])
        self.assertAlmostEqual(result["terminal_solve_s"], .4)
        self.assertTrue(result["inertial_ba"])
        self.assertTrue(result["last_fused"])

    def test_duplicate_frame_does_not_hide_a_missing_image_or_failed_seed(self):
        self.write_csv("image_selection.csv", "frame timestamp_ns", enumerate((10, 20, 30)))
        self.write_csv("progress.csv", "timestamp_ns status valid",
                       [(t, "tracking", 1) for t in (10, 10, 30)])
        self.assertEqual(batch.continuity(self.root)["visual_missing_frames"], 1)
        (self.root / "monocular_initialization.json").write_text('{"second_frame":null}')
        stats = batch.continuity(self.root)
        self.assertFalse(stats["visual_continuous"])
        self.assertIsNone(stats["visual_start_s"])
        self.assertEqual(stats["visual_missing_frames"], 3)

    def test_range_cohorts_do_not_include_unscaled_or_missing_references(self):
        self.assertEqual(batch.tracking_support([{"frame": "1"}]), {})
        row = dict(frame="2", flow_reference=50, range_known=50, near_reference=20,
                   flow_tracked=32, near_flow=10, near_after_prefilter=9, near_tracked=12,
                   track_prefilter_rejected=3, rotated_flow_added=4,
                   temporal_corners=1800, temporal_forward=350,
                   temporal_triangulated=72, temporal_verified=25)
        stats = batch.tracking_support([row, dict(row, range_known=0)])
        self.assertEqual(stats["range_frames"], 1)
        self.assertEqual(stats["far_reference"], 30)
        self.assertEqual(stats["far_flow"], 22)
        self.assertEqual(stats["far_after_prefilter"], 20)
        self.assertEqual(stats["near_after_prefilter"], 9)
        self.assertEqual(stats["near_tracked"], 12)
        self.assertEqual(stats["rotated_flow_added"], 8)
        self.assertEqual(stats["temporal_verified"], 50)
        with self.assertRaisesRegex(ValueError, "frame 2"):
            batch.tracking_support([dict(row, near_after_prefilter=6)])

    def test_pending_pixels_are_not_counted_as_map_tracks(self):
        row = dict(frame=3, flow_reference=0, range_known=0,
                   rotated_flow_added=0, temporal_corners=0, temporal_forward=0,
                   temporal_triangulated=0, temporal_verified=0, candidates_before=14,
                   candidates_carried=9, candidates_after=23, near_dominated=0,
                   background_refit=0, history_added=3, candidates_recovered=2)
        stats = batch.tracking_support([row])
        self.assertEqual(stats["candidates_carried"], 9)
        self.assertEqual(stats["candidates_added"], 14)
        self.assertEqual(stats["history_added"], 3)
        self.assertEqual(stats["candidates_recovered"], 2)
        merged = dict(row, temporal_combined=1, temporal_verified=16,
                      temporal_corners=1800, temporal_forward=653, temporal_triangulated=36)
        self.assertEqual(batch.tracking_support([merged])["temporal_combined_frames"], 1)
        self.assertNotIn("near_reference", stats)
        for bad in (dict(candidates_carried=15), dict(candidates_after=8),
                    dict(background_refit=1), dict(candidates_recovered=15),
                    dict(temporal_combined=1), dict(temporal_combined=2)):
            with self.assertRaises(ValueError):
                batch.tracking_support([dict(row, **bad)])

    def test_invalid_joint_cost_cannot_abort_report_or_count_as_refined(self):
        (self.root / "run.json").write_text('{"completed":true,"inertial_ba":true}')
        for value in ("nan", "inf", 120):
            self.write_csv("multiview.csv", "stage states pixels initial_cost final_cost",
                           [("refinement", 2, 34, 100, value)])
            stats = batch.continuity(self.root)
            self.assertFalse(stats["terminal_refined"])
            batch.save(self.root / "metrics.json", stats)

    def test_replay_subset_does_not_expand_to_unrelated_runs(self):
        catalog = [{"id": 1}, {"id": 2}]
        jobs = batch.select_jobs(catalog, [2, 1], ["lh", "rh"], ["mono", "stereo"],
                                 ["001_lh_stereo", "002_rh_mono", "002_rh_stereo",
                                  "002_rh_mono"])
        self.assertEqual(jobs, [(catalog[1], "rh", ["mono", "stereo"]),
                                (catalog[0], "lh", ["stereo"])])
        with self.assertRaisesRegex(ValueError, "excluded"):
            batch.select_jobs(catalog, [1], ["lh"], ["mono"], ["002_rh_mono"])

    def test_viewer_changes_only_the_display_arguments(self):
        record = {"id": 9, "name": "sample"}
        for gui, close in ((False, False), (True, False), (True, True)):
            args = SimpleNamespace(output=self.root / f"out_{gui}_{close}",
                                   gui=gui, exit_on_finish=close, scratch=None,
                                   scripts=self.root / "scripts", modes=["mono", "stereo"],
                                   online_only=False, right_ms=-13.25, binary=self.root / "bin",
                                   rescore=False)
            with patch.object(batch, "prepare", return_value=(self.root, {})), \
                    patch.object(batch, "summarize", return_value={"continuous": True}), \
                    patch.object(batch.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
                batch.run_pair(args, record, "rh")
            self.assertEqual(run.call_count, 2)
            for mode, call in zip(args.modes, run.call_args_list):
                cmd = call[0][0]
                self.assertEqual("--gui" in cmd, gui)
                self.assertEqual("--exit-on-finish" in cmd, close)
                self.assertEqual("--monocular" in cmd, mode == "mono")
                self.assertNotIn("--online-only", cmd)
                self.assertIn("--rolling-shutter", cmd)
                self.assertIn("--track-outliers", cmd)
                self.assertEqual(cmd[cmd.index("--imu-offset-s") + 1], "-0.01325")
                self.assertEqual(cmd[cmd.index("--image-rate-hz") + 1], "20")

    def test_live_and_headless_results_cannot_be_mixed_on_resume(self):
        exe = self.root / "candidate"
        exe.write_bytes(b"binary")
        args = SimpleNamespace(binary=exe, output=self.root / "out", dataset=self.root,
                               cache=self.root, online_only=False, left_ms=-12.25, right_ms=-13.25,
                               gui=True, exit_on_finish=True)
        batch.freeze_inputs(args)
        self.assertTrue(json.loads((args.output / "batch.json").read_text())["gui"])
        args.binary = exe
        args.gui = False
        with self.assertRaisesRegex(ValueError, "different inputs"):
            batch.freeze_inputs(args)

    def test_only_mono_jobs_skip_decoding_the_right_video(self):
        name = "worldcode_A_2026-10-28-15-15-12"
        (self.root / "oss" / name).mkdir(parents=True)
        (self.root / "calib").mkdir()
        (self.root / "calib/20261028.yaml").touch()
        args = SimpleNamespace(cache=self.root, scripts=self.root / "scripts",
                               modes=["mono", "stereo"], scratch=None,
                               imu_correction=None, rescore=False)
        for modes in (["mono"], ["stereo"], ["mono", "stereo"]):
            args.output = self.root / "_".join(modes)
            with self.subTest(modes=modes), patch.object(
                    batch.subprocess, "run", side_effect=OSError("stop before decoding")) as run:
                batch.run_pair(args, {"id": 1, "name": name, "lh": "gt.tum"}, "lh", modes)
                self.assertTrue(run.called)
                for call in run.call_args_list:
                    self.assertEqual("--monocular" in call[0][0], modes == ["mono"])
                    self.assertEqual("--paired-timestamps" in call[0][0], modes == ["mono"])

    def test_rescore_replaces_only_scoring_errors(self):
        args = SimpleNamespace(output=self.root, modes=["mono"], scratch=None,
                               rescore=True, online_only=False)
        (self.root / "001_lh_mono").mkdir()
        meta = self.root / "meta/001_lh"
        meta.mkdir(parents=True)
        (meta / "ready.json").write_text("{}")
        saved = self.root / "001_lh_mono.metrics.json"
        for code in (0, 1):
            saved.write_text(json.dumps(dict(exit_code=code, error="failed", elapsed_s=1.2)))
            with patch.object(batch, "summarize", return_value=dict(continuous=True)):
                row, = batch.run_pair(args, {"id": 1, "name": "sample"}, "lh")
            self.assertEqual(row["elapsed_s"], 1.2)
            self.assertEqual(row.get("error"), "failed" if code else None)

    def test_rescore_missing_run_preserves_prepare_failure(self):
        args = SimpleNamespace(output=self.root, modes=["mono", "stereo"],
                               scratch=None, rescore=True)
        saved = self.root / "001_lh_mono.metrics.json"
        old = {"error": "Preparation failed", "completed": False, "continuous": False}
        saved.write_text(json.dumps(old))
        stats = batch.run_pair(args, {"id": 1, "name": "sample"}, "lh")
        self.assertEqual(stats[0], old)
        self.assertEqual(json.loads(saved.read_text()), old)
        self.assertFalse((self.root / "001_lh_stereo.metrics.json").exists())

    def test_stereo_capture_times_survive_the_archive_and_are_checked_on_replay(self):
        import run_worldcode_completion as completion
        raw, saved = self.root / "mav0", self.root / "meta"
        saved.mkdir()
        for name in ("cam0", "cam1", "imu0"):
            (raw/name).mkdir(parents=True)
            (raw/name/"sensor.yaml").write_text("data: test\n")
            (raw/name/"data.csv").write_text("100,first\n200,second\n")
        captures = raw/"cam1/capture.csv"
        captures.write_text("100,101\n200,202\n")
        (raw/"mask0.png").write_bytes(b"mask")
        with patch.object(batch, "decode", return_value=raw), \
             patch.object(batch, "truth_intervals", return_value=[]):
            batch.prepare(None, {"lh": "truth", "name": "sample"}, "lh", None, saved)
        self.assertEqual((saved/"cam1/capture.csv").read_bytes(), captures.read_bytes())
        completion.check_metadata(saved, raw)
        captures.write_text("100,101\n200,204\n")
        with self.assertRaisesRegex(ValueError, "capture.csv"):
            completion.check_metadata(saved, raw)
        completion.check_metadata(saved, raw, monocular_only=True)
        (raw/"mask0.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "mask0.png"):
            completion.check_metadata(saved, raw, monocular_only=True)
        import run_vins_mono_init as vins
        with self.assertRaisesRegex(ValueError, "mask0.png"):
            vins.verify_sensors(self.root, "", raw)

    def test_snapshot_includes_masks_and_detects_changed_executable(self):
        exe = self.root / "candidate"
        exe.write_bytes(b"original")
        args = SimpleNamespace(binary=exe, output=self.root, dataset=self.root, cache=self.root,
                               online_only=False, left_ms=-12.25, right_ms=-13.25)
        batch.freeze_inputs(args)
        self.assertEqual(len(list((args.scripts.parent / "config/fisheye_masks/ISuit-V3")
                                  .glob("*.png"))), 4)
        exe.write_bytes(b"rebuild")
        self.assertEqual(args.binary.read_bytes(), b"original")
        args.binary = exe
        with self.assertRaisesRegex(ValueError, "different inputs"):
            batch.freeze_inputs(args)

    def test_replay_uses_frozen_calibration_for_every_date(self):
        exe = self.root / "candidate"
        exe.write_bytes(b"binary")
        folder = self.root / "calib"
        folder.mkdir()
        for day in ("20261028", "20261030"):
            (folder / (day + ".yaml")).write_text(day)
        args = SimpleNamespace(binary=exe, output=self.root / "out", dataset=self.root,
                               cache=self.root, online_only=False, left_ms=-12.25, right_ms=-13.25)
        batch.freeze_inputs(args)
        (folder / "20261030.yaml").write_text("different rectification")
        frozen = args.scripts.parent / "calib"
        self.assertEqual((frozen / "20261028.yaml").read_text(), "20261028")
        self.assertEqual((frozen / "20261030.yaml").read_text(), "20261030")
        args.binary = exe
        with self.assertRaisesRegex(ValueError, "different inputs"):
            batch.freeze_inputs(args)

    def test_imu_profile_is_frozen_and_checked_on_resume(self):
        exe = self.root / "exe"
        exe.write_bytes(b"binary")
        profile = self.root / "sensor.yaml"
        profile.write_text("original")
        args = SimpleNamespace(binary=exe, output=self.root / "out", dataset=self.root,
                               cache=self.root, online_only=False, left_ms=-12.25, right_ms=-13.25,
                               imu_correction=profile)
        batch.freeze_inputs(args)
        profile.write_text("changed")
        self.assertEqual((args.scripts.parent / "imu_correction.yaml").read_text(), "original")
        args.binary = exe
        with self.assertRaisesRegex(ValueError, "different inputs"):
            batch.freeze_inputs(args)
        args.imu_correction = None
        with self.assertRaisesRegex(ValueError, "different inputs"):
            batch.freeze_inputs(args)

    def test_imu_gaps_and_retry_statistics(self):
        self.write_csv("vislam.csv", "timestamp_ns status retry_checked retry_removed retry_reanchored",
                       [(1, "imu_gap", 0, 0, 0), (2, "initialized", 0, 0, 0),
                        (3, "fused", 24, 3, 1), (4, "imu_gap", 0, 0, 0)])
        result = batch.continuity(self.root)
        self.assertEqual(result["imu_gaps_before_init"], 1)
        self.assertEqual(result["imu_gaps_after_init"], 1)
        self.assertEqual(result["retry_frames"], 1)
        self.assertEqual(result["retry_fused"], 1)
        self.assertEqual(result["retry_reanchored"], 1)
        self.assertEqual(result["retry_removed"], 3)


if __name__ == "__main__":
    unittest.main()
