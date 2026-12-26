"""Offline VI completion regression tests, no recorded sequences required."""
import argparse
from contextlib import redirect_stderr
import csv
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vislam_completion import data, inertial, metrics
from vislam_completion.inertial import State


EPOCH = 1_793_000_000_000_000_123
STEP = 50_000_000
G = np.array([0., 0., 9.81])


def fixture(n=16):
    times = EPOCH + np.arange(n, dtype=np.int64)*STEP
    stamps = np.arange(EPOCH-5_000_000, times[-1]+10_000_000, 5_000_000)
    imu = inertial.IMU(stamps, np.tile([0, 0, 0, 0, 0, -9.81], (len(stamps), 1)),
                       np.eye(3), 20_000_000)
    v = np.array([.2, 0., 0.])
    original = [State(np.eye(3), v*(i*.05), v, np.zeros(3), np.zeros(3)) for i in range(n)]
    return SimpleNamespace(time=times, imu=imu, offset_ns=-3_125_017, gravity=G,
                           original=original, sessions=np.ones(n, dtype=np.int64))


class Completion(unittest.TestCase):
    def test_single_and_batch_cli_share_options_and_reject_incompatible_modes(self):
        from run_worldcode_completion import command
        from vislam_completion.options import parse_options
        flags = ["--scope", "all", "--viba", "--source", "online", "--revisit",
                 "--reinitialize", "--timeline", "camera", "--features", "128",
                 "--max-extrapolation-s", "20", "--imu-offset-s", "-0.01325",
                 "--edge-hold-ms", "12", "--evaluate"]
        job = parse_options(argparse.ArgumentParser(), flags)
        call = command(job, "mav0", "run", "post")
        self.assertEqual(call[2:5], ["mav0", "run", "post"])
        self.assertEqual(job, parse_options(argparse.ArgumentParser(), call[5:]))
        recovery = parse_options(argparse.ArgumentParser(), ["--recover", "--evaluate"])
        self.assertTrue(recovery.viba)
        call = command(recovery, "mav0", "run", "post", "mono")
        self.assertIn("--recover", call)
        for invalid in (["--revisit"], ["--source", "local"], ["--edge-hold-ms", "5"],
                        ["--recover", "--edge-hold-ms", "21"],
                        ["--viba", "--max-imu-ms", "5", "--edge-hold-ms", "6"],
                        ["--recover", "--source", "online"], ["--recover", "--scope", "all"],
                        ["--recover", "--repair-status", "imu_bridge"],
                        ["--viba", "--scope", "all", "--source", "local",
                         "--repair-status", "tracking"],
                        flags+["--refit-tail-s", "1.5"], ["--max-extrapolation-s", "nan"]):
            with self.subTest(invalid=invalid), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_options(argparse.ArgumentParser(), invalid)

    def test_forward_reverse_with_rotation_response_and_fractional_endpoints(self):
        d = fixture()
        s = d.original[1]
        s.r = inertial.exp([.24, -.1, .31])
        s.bg = np.array([.03, -.11, .001])
        s.ba = np.array([.05, 0., -.03])
        d.imu.response[1, 0] = .005
        d.imu.x += np.random.RandomState(3).normal(size=d.imu.x.shape)
        start, stop = d.time[[0, -1]] + d.offset_ns
        dt, _, _ = d.imu.samples(start, stop)
        self.assertAlmostEqual(dt.sum(), .75, places=13)
        a = d.imu.predict(s, start, stop, G)
        b = d.imu.predict(a, stop, start, G)
        for key in ("r", "p", "v", "ba", "bg"):
            np.testing.assert_allclose(getattr(s, key), getattr(b, key), atol=1.e-12)

    def test_leading_mid_trailing_and_unchanged_anchors(self):
        d = fixture()
        truth = list(d.original)
        for i in [0, 1, 5, 6, 7, 14, 15]:
            d.original[i] = None
        filled, reasons, gaps = inertial.fill(d, 1.)
        self.assertEqual([g["filled"] for g in gaps], [2, 3, 2])
        self.assertEqual(reasons[0], "imu_backward")
        self.assertEqual(reasons[7], "imu_bidirectional")
        self.assertEqual(reasons[-1], "imu_forward")
        for i, s in enumerate(filled):
            np.testing.assert_allclose(s.p, truth[i].p, atol=1.e-12)
            np.testing.assert_allclose(s.v, truth[i].v, atol=1.e-12)
            if d.original[i]:
                self.assertIs(d.original[i], s)
        self.assertEqual(metrics.coverage(d, filled)["segments"], 1)
        self.assertEqual(metrics.coverage(d, d.original)["segments"], 2)

    def test_two_sided_closure(self):
        d = fixture(5)
        d.original[1:4] = [None]*3
        d.original[4].p += [.1, 0, 0]
        result, _, gaps = inertial.fill(d, 0.)
        self.assertAlmostEqual(gaps[0]["closure_cm"], 10.)
        self.assertAlmostEqual(result[2].p[0], .07)
        self.assertAlmostEqual(result[2].v[0], .95)

    def test_packet_gap_splits_propagation_and_scoring(self):
        d = fixture()
        keep = abs(d.imu.t - d.time[6]) > 32_000_000
        d.imu = inertial.IMU(d.imu.t[keep], d.imu.x[keep], np.eye(3), 20_000_000)
        d.original[4:9] = [None]*5
        out, reasons, gaps = inertial.fill(d, 1.)
        self.assertIsNone(out[6])
        self.assertEqual(reasons[5:8], ["imu_forward", "imu_discontinuity", "imu_backward"])
        self.assertTrue(gaps[0]["imu_break"])
        self.assertEqual(metrics.coverage(d, out)["segments"], 2)
        with self.assertRaises(ValueError):
            d.imu.samples(d.time[5], d.time[7])

    def test_limits_and_session_boundaries(self):
        d = fixture()
        d.original[:4] = [None]*4
        d.original[7:9] = [None]*2
        d.sessions[9:] = 2
        out, why, _ = inertial.fill(d, .10)
        self.assertEqual(why[:3], ["extrapolation_limit", "extrapolation_limit", "imu_backward"])
        self.assertIsNone(out[7])
        self.assertEqual(why[8], "session_boundary")
        with self.assertRaises(ValueError):
            inertial.IMU([1, 1], np.zeros((2, 6)), np.eye(3), 1)

    def test_edge_hold_is_optional_bounded_and_never_crosses_dropped_packets(self):
        d = fixture()
        t = d.time + d.offset_ns
        keep = (d.imu.t >= t[0]+5_000_000) & (d.imu.t <= t[-1]-5_000_000)
        keep &= abs(d.imu.t - t[6]) > 32_000_000
        imu = inertial.IMU(d.imu.t[keep], d.imu.x[keep], np.eye(3), 20_000_000)
        d.imu = imu
        d.original[0] = d.original[-1] = None
        imu.hold_edges(t[0], t[-1], 5_000_000)
        out, _, _ = inertial.fill(d, 1.)
        self.assertIsNone(out[0])
        self.assertIsNone(out[-1])
        imu.hold_edges(t[0], t[-1], 10_000_000)
        out, _, _ = inertial.fill(d, 1.)
        np.testing.assert_allclose(out[0].p, np.zeros(3), atol=1e-10)
        np.testing.assert_allclose(out[-1].p, [.15, 0, 0], atol=1e-10)
        self.assertEqual(imu.held_ns(t[0]), t[0]-imu.measured_start)
        self.assertEqual(imu.held_ns(t[-1]), t[-1]-imu.measured_end)
        self.assertFalse(imu.covers(t[5], t[7]))
        self.assertFalse(imu.covers(imu.measured_start-10_000_001, t[1]))
        self.assertFalse(imu.covers(t[-2], imu.measured_end+10_000_001))
        self.assertIsNone(inertial.fill(d, 0.)[0][0])

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("gtsam", "cv2", "yaml")),
                         "Optional offline VIBA dependencies")
    def test_edge_hold_needs_direct_visual_support_and_a_vi_window(self):
        from vislam_completion.viba import check_gap_support, optimize
        d = fixture()
        d.source = "terminal"
        d.original[:5] = [None]*5
        d.imu = inertial.IMU(d.imu.t[3:], d.imu.x[3:], np.eye(3), 20_000_000)
        d.imu.hold_edges(d.time[0]+d.offset_ns, d.time[-1]+d.offset_ns, 20_000_000)
        info = {}
        votes = dict.fromkeys(range(1, 5), 50)
        self.assertFalse(check_gap_support(d, 0, 16, votes, info))
        self.assertEqual(info["reason"], "unverified_boundary_pose")
        votes[0] = 10
        self.assertTrue(check_gap_support(d, 0, 16, votes, {}))
        short = fixture(2)
        short.source = "online"
        short.original[0] = None
        out, _, _ = inertial.fill(short, 1.)
        _, _, status = optimize(short, out, "gaps", 60)
        self.assertEqual(status["status"], "rejected")
        self.assertEqual(status["windows"][0]["reason"], "insufficient_window")

    def test_releasing_trailing_priors_obeys_imu_and_session_boundaries(self):
        d = fixture()
        d.source = "online"
        self.assertIsNone(inertial.tail_anchor(d, d.original, .15))
        d.original[12:] = [None]*4
        out, _, _ = inertial.fill(d, 1.)
        self.assertEqual(inertial.tail_anchor(d, out, .15), (8, 11))
        self.assertIsNone(inertial.tail_anchor(d, out, 5.))
        d.source = "terminal"
        self.assertIsNone(inertial.tail_anchor(d, out, .15))
        d.source = "online"
        d.sessions[10:] = 2
        self.assertIsNone(inertial.tail_anchor(d, out, .15))

    def test_tail_release_on_the_original_rate_limited_clock(self):
        d = fixture(32)
        d.source = "online"
        d.selected = np.arange(32) % 2 == 0
        d.original[1::2] = [None]*16
        out, _, _ = inertial.fill(d, 1.)
        # Frame 31 was intentionally skipped, frame 30 was published.
        self.assertIsNone(inertial.tail_anchor(d, out, .3))
        d.original[24:] = [None]*8
        out, _, _ = inertial.fill(d, 1.)
        self.assertEqual(inertial.tail_anchor(d, out, .3), (16, 22))
        d.original[18] = None
        self.assertIsNone(inertial.tail_anchor(d, out, .3))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @staticmethod
    def write(path, rows):
        with path.open("w", newline="") as f:
            csv.writer(f).writerows(rows)

    def archive(self):
        d = fixture()
        a = self.root / "mav0"
        for sub in ["imu0", "cam0"]:
            (a / sub).mkdir(parents=True)
        self.write(a / "imu0/data.csv", [[t, *r] for t, r in zip(d.imu.t, d.imu.x)])
        self.write(a / "cam0/data.csv", [[t, f"{i}.png"] for i, t in enumerate(d.time)])
        r = self.root / "run"
        data.save_trajectory(r, d, d.original)
        self.write(r / "vislam.csv", [["timestamp_ns", "offset_ns"], [d.time[-1], d.offset_ns]])
        self.write(r / "image_selection.csv", [["timestamp_ns"], *[[t] for t in d.time]])
        lines = (r / "trajectory_imu.csv").read_text().splitlines()
        # Omit two rows and mark another invalid. Their original states
        # deliberately remain in inertial_states.csv, and must not leak.
        lines[5] = lines[5].replace(",1,0,tracking", ",0,0,tracking")
        (r / "trajectory_imu.csv").write_text("\n".join([lines[0]]+lines[3:])+"\n")
        return a, r

    def test_recovery_uses_only_first_pass_coverage_and_an_explicit_local_frame(self):
        a, r = self.archive()
        d = fixture()
        # Raw frame count, truth and quality scores must not drive the plan.
        self.write(a / "cam0/data.csv", [[t, ""] for t in range(48)])
        (r / "metrics.json").write_text("unreadable")
        self.write(r / "online_poses.csv", [["timestamp_ns", "valid"],
                   *[[t, int(i < 4)] for i, t in enumerate(d.time)]])
        plan = data.recovery_plan(a, r)
        self.assertEqual((plan["source"], plan["scope"]), ("terminal", "gaps"))
        self.assertEqual(plan["valid_terminal"], 13)
        self.write(r / "trajectory_imu.csv", [["timestamp_ns", "valid"], [d.time[1], 0]])
        plan = data.recovery_plan(a, r)
        self.assertEqual((plan["source"], plan["selected"]), ("online", 16))
        self.assertTrue(plan["revisit"])
        self.assertEqual(plan["refit_tail_s"], 1.5)
        self.assertFalse(plan["reinitialize"])
        self.write(r / "online_poses.csv", [["timestamp_ns"], *[[t] for t in d.time[:3]]])
        plan = data.recovery_plan(a, r)
        self.assertTrue(plan["reinitialize"])
        self.assertEqual(plan["source"], "online")
        self.assertEqual(plan["refit_tail_s"], 0.)
        (r / "online_poses.csv").unlink()
        plan = data.recovery_plan(a, r)
        self.assertEqual((plan["source"], plan["scope"]), ("local", "all"))
        self.assertEqual(plan["reason"], "no_metric_frame")
        with self.assertRaisesRegex(ValueError, "No first-pass"):
            data.recovery_plan(a, a)

    def test_only_valid_pose_rows_are_anchors(self):
        a, r = self.archive()
        d = data.load(a, r)
        self.assertEqual(d.offset_ns, -3_125_017)
        self.assertEqual(d.original.count(None), 3)
        self.assertIsNone(d.original[4])
        out, _, _ = inertial.fill(d, .1)
        data.save_trajectory(self.root / "new", d, out)
        self.assertEqual(len(data.rows(self.root / "new/trajectory_imu.csv")), 16)
        self.assertTrue((self.root / "new/trajectory_imu.tum").read_text().startswith(
            "1793000000.000000123 "))
        self.write(r / "image_selection.csv", [["timestamp_ns"], [EPOCH+1]])
        with self.assertRaisesRegex(ValueError, "timestamps disagree"):
            data.load(a, r)

    def test_only_automatic_rejected_online_anchors_can_trigger_one_retry(self):
        from complete_vislam_trajectory import retry_from_flow
        online = dict(source="online", reinitialize=False)
        rejected = dict(status="rejected", windows=[dict(reason="insufficient_gap_coverage")])
        self.assertTrue(retry_from_flow(online, rejected))
        for other in (None, dict(online, source="terminal"), dict(online, source="local"),
                      dict(online, reinitialize=True)):
            self.assertFalse(retry_from_flow(other, rejected))
        for status in ("accepted", "partial", "no_eligible_intervals"):
            self.assertFalse(retry_from_flow(online, dict(rejected, status=status)))
        self.assertFalse(retry_from_flow(online, dict(
            rejected, windows=[dict(reason="no_observations")])))

    def test_batch_does_not_require_original_truth_library_or_videos_for_imu(self):
        from contextlib import redirect_stdout
        import hashlib
        from unittest.mock import patch
        import run_worldcode_completion as batch
        dataset, run = self.archive()
        root = self.root / "batch"
        output = self.root / "results"
        (root / "meta").mkdir(parents=True)
        dataset.rename(root / "meta/001_lh")
        run.rename(root / "001_lh_mono")
        name = "worldcode_A_2026-10-28-00-01-02_0"
        self.write(root / "index.csv", [["id", "name", "lh"], [1, name, "no-truth.tum"]])
        (root / "001_lh_mono.metrics.json").write_text(json.dumps(
            dict(id=1, name=name, mode="mono", hand="lh", completed=True, continuous=True)))
        script = "scripts/prepare_worldcode.py"
        path = root / "inputs" / script
        path.parent.mkdir(parents=True)
        path.write_text("raise AssertionError('unexpected video decoding')")
        (root / "batch.json").write_text(json.dumps(dict(
            dataset="removed-dataset", cache="removed-cache",
            inputs={script: hashlib.sha256(path.read_bytes()).hexdigest()})))
        cmd = ["run_worldcode_completion.py", str(root), str(output), "--cases", "001_lh_mono"]
        with patch.object(sys, "argv", cmd), redirect_stdout(io.StringIO()):
            self.assertEqual(batch.main(), 0)
            self.assertEqual(batch.main(), 0)
        row = json.loads((output / "001_lh_mono.completion.json").read_text())
        self.assertTrue(row["used_metadata"])
        self.assertEqual(row["added"], 3)
        self.assertEqual(row["remaining"], 0)
        self.assertNotIn("accuracy", json.loads((output / "001_lh_mono/report.json").read_text()))
        for invalid in ([2, name], [1, "../"+name], [1, ""]):
            self.write(root / "index.csv", [["id", "name"], invalid])
            with self.assertRaisesRegex(ValueError, "Invalid sequence"):
                batch.archive_index(root / "index.csv")

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("gtsam", "cv2", "yaml")),
                         "Optional offline VIBA dependencies")
    def test_recovery_keeps_failed_diagnostics_and_restarts_from_the_imu_fill(self):
        from contextlib import redirect_stdout
        from unittest.mock import patch
        import complete_vislam_trajectory as tool
        from run_worldcode_completion import summarize
        from vislam_completion.options import parse_options
        a, r = self.archive()
        job = replace(data.load(a, r, mode="mono"), source="online")
        initial = dict(reason="online_only", source="online", selected=16, valid_online=13,
                       valid_terminal=0, scope="all", reinitialize=False,
                       revisit=True, refit_tail_s=1.5)
        rejection = dict(status="rejected", accepted=0, requested=1,
                         windows=[dict(accepted=False, begin=0, end=16,
                                       reason="insufficient_gap_coverage")])
        accepted = dict(status="accepted", accepted=1, requested=1, revisit_inliers=0,
                        reinitialize=True, windows=[dict(accepted=True)])
        args = parse_options(argparse.ArgumentParser(), ["--recover"])
        args.dataset, args.run, args.mode = a, r, "mono"
        for final in (accepted, rejection):
            args.output = self.root / final["status"]
            answers = [([None]*16, {}, rejection), (inertial.fill(job, 5.)[0], {}, final)]
            with redirect_stdout(io.StringIO()), patch.object(data, "load", return_value=job), \
                    patch.object(data, "recovery_plan", return_value=dict(initial)), \
                    patch("vislam_completion.viba.optimize", side_effect=answers) as solve:
                self.assertEqual(tool.run(args), 0 if final["accepted"] else 2)
            self.assertEqual(solve.call_count, 2)
            first, again = solve.call_args_list
            self.assertIs(first.args[1], again.args[1])
            self.assertTrue(again.kwargs["reinitialize"])
            self.assertTrue(again.kwargs["revisit_enabled"])
            result = json.loads((args.output / "report.json").read_text())
            self.assertEqual(result["recovery"]["rejected_viba"], rejection)
            self.assertEqual(result["viba"], final)
            self.assertEqual(summarize(result)["rejected_reasons"], "insufficient_gap_coverage")
            self.assertEqual((args.output / "viba").exists(), bool(final["accepted"]))
            self.assertNotIn("accuracy", result)
            self.assertEqual(args.source, "auto")

    def test_legacy_calibrations_stay_outside_first_pass_and_require_matching_metadata(self):
        import hashlib
        import run_worldcode_completion as batch
        a, r = self.archive()
        prep = r / "inputs/scripts"
        prep.mkdir(parents=True)
        (prep / "prepare_worldcode.py").write_bytes(b"frozen")
        (a / "calib").mkdir()
        src = a / "calib/20261028.yaml"
        src.write_bytes(b"original calibration")
        dest = self.root / "results"
        args = SimpleNamespace(cache=a, output=dest, scripts=prep)
        config = dict(inputs={"scripts/prepare_worldcode.py": hashlib.sha256(b"frozen").hexdigest()})
        catalog = [dict(name="worldcode_x_2026-10-28-00-00-00_0")]
        files = batch.legacy_inputs(args, config, catalog)
        batch.stage_legacy_inputs(args, files)
        self.assertFalse((r / "inputs/calib").exists())
        self.assertEqual((args.scripts / "prepare_worldcode.py").read_bytes(), b"frozen")
        src.write_bytes(b"unrelated calibration")
        args.scripts = prep
        resumed = batch.legacy_inputs(args, config, catalog)
        self.assertEqual(resumed["calib/20261028.yaml"][1], files["calib/20261028.yaml"][1])
        config["inputs"]["calib/20261028.yaml"] = "archived"
        self.assertFalse(batch.legacy_inputs(args, config, catalog))
        saved = self.root / "meta"
        for key in ("cam0/data.csv", "cam0/sensor.yaml", "imu0/sensor.yaml", "cam1/sensor.yaml"):
            for root in (a, saved):
                (root / key).parent.mkdir(parents=True, exist_ok=True)
                (root / key).write_bytes(b"archived")
        batch.check_metadata(saved, a)
        for key in ("imu0/sensor.yaml", "cam0/data.csv", "cam1/sensor.yaml"):
            (a / key).write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "disagree"):
                batch.check_metadata(saved, a)
            if key.startswith("cam1/"):
                batch.check_metadata(saved, a, monocular_only=True)
            (a / key).write_bytes(b"archived")

    def test_cli_keeps_inputs_and_completed_outputs_immutable(self):
        import complete_vislam_trajectory as tool
        from contextlib import redirect_stdout
        from vislam_completion.options import parse_options
        a, r = self.archive()
        original = {p: p.read_bytes() for p in r.iterdir()}
        args = parse_options(argparse.ArgumentParser(), [])
        args.dataset, args.run, args.mode = a, r, None
        for dest in (a, r, r / "nested", a / "nested", self.root):
            args.output = dest
            with self.assertRaisesRegex(ValueError, "separate"):
                tool.run(args)
        args.output = self.root / "post"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(tool.run(args), 0)
        report = json.loads((args.output / "report.json").read_text())
        self.assertEqual(report["coverage"]["filled"]["added"], 3)
        self.assertNotIn("accuracy", report)
        self.assertNotIn("viba", report)
        with self.assertRaisesRegex(ValueError, "separate"):
            tool.run(args)
        self.assertEqual(original, {p: p.read_bytes() for p in r.iterdir()})

    def test_camera_timeline_and_explicit_repair_have_an_audit_trail(self):
        a, r = self.archive()
        lines = (r / "trajectory_imu.csv").read_text().splitlines()
        lines[2] = lines[2].replace("tracking", "imu_bridge")
        (r / "trajectory_imu.csv").write_text("\n".join(lines)+"\n")
        d = fixture()
        extra = EPOCH + 7*STEP + STEP//2
        self.write(a / "cam0/data.csv", [[t, ""] for t in sorted([*d.time, extra])])
        self.assertEqual(len(data.load(a, r).time), len(d.time))
        job = data.load(a, r, timeline="camera", repair_status=["imu_bridge"])
        self.assertEqual(len(job.time), 17)
        self.assertEqual(job.diagnostics["excluded"], 1)
        self.assertEqual(job.diagnostics["invalid"], 1)
        out, reasons, _ = inertial.fill(job, 1.)
        data.save_audit(self.root / "frames.csv", job, out, out, reasons, {})
        log = data.rows(self.root / "frames.csv")
        self.assertEqual(log[3]["input_status"], "imu_bridge")
        self.assertEqual(log[3]["original"], "")
        self.assertEqual(log[4]["input_valid"], "0")
        self.assertEqual(log[8]["input_status"], "")
        self.assertEqual(log[8]["first_pass_selected"], "0")
        self.assertEqual(log[8]["final"], "imu_bidirectional")
        self.assertEqual(metrics.coverage(job, out)["added_outside_selection"], 1)
        self.assertEqual(metrics.coverage(job, out)["added_at_selected"], 4)
        self.assertEqual(metrics.coverage(job, job.original)["segments"], 2)
        np.testing.assert_allclose(out[8].p, [.075, 0., 0.], atol=1.e-12)

    def test_batch_decodes_only_when_images_are_needed(self):
        from run_worldcode_completion import can_use_metadata
        dataset, run = self.archive()
        args = SimpleNamespace(viba=False, source="auto", timeline="selected", scope="gaps",
                               repair_status=[])
        self.assertTrue(can_use_metadata(args, run, dataset))
        args.viba = True
        self.assertFalse(can_use_metadata(args, run, dataset))
        valid = [[r["timestamp_ns"]] for r in data.rows(run / "trajectory_imu.csv")
                 if r["valid"] == "1"]
        self.write(run / "image_selection.csv", [["timestamp_ns"], *valid])
        self.assertTrue(can_use_metadata(args, run, dataset))
        args.scope = "all"
        self.assertFalse(can_use_metadata(args, run, dataset))
        args.scope = "gaps"
        args.repair_status = ["imu_bridge"]
        self.assertFalse(can_use_metadata(args, run, dataset))
        args.viba = False
        (dataset / "imu0/data.csv").unlink()
        self.assertFalse(can_use_metadata(args, run, dataset))

    def test_online_only_map_export_is_not_a_terminal_solution(self):
        from run_worldcode_completion import can_use_metadata
        a, r = self.archive()
        d = fixture()
        (r / "run.json").write_text('{"completed":true,"inertial_ba":false}')
        # Keep the map file and its companion states to catch silent fallback.
        columns = ["odom_from_body_"+k for k in "tx ty tz qx qy qz qw".split()]
        self.write(r / "online_poses.csv", [["timestamp_ns", *columns],
                   *[[d.time[i], *d.original[i].p, 0, 0, 0, 1] for i in range(5, 16)]])
        self.write(r / "vislam.csv", [
            "timestamp_ns offset_ns gx gy gz bgx bgy bgz bax bay baz status".split(),
            [d.time[5], d.offset_ns, *G, 0, 0, 0, 0, 0, 0, "initialized"]])
        job = data.load(a, r)
        self.assertEqual(job.source, "online")
        self.assertEqual(job.original.count(None), 5)
        self.assertEqual(job.diagnostics["velocity_sources"]["terminal"], 0)
        plan = data.recovery_plan(a, r)
        self.assertEqual((plan["source"], plan["valid_terminal"]), ("online", 0))
        with self.assertRaisesRegex(ValueError, "inertial_ba"):
            data.load(a, r, source="terminal")
        # Even a complete map export must not suppress VIBA image decoding.
        valid = [[row["timestamp_ns"]] for row in data.rows(r / "trajectory_imu.csv")
                 if row["valid"] == "1"]
        self.write(r / "image_selection.csv", [["timestamp_ns"], *valid])
        options = SimpleNamespace(viba=True, source="auto", timeline="selected",
                                  scope="gaps", repair_status=[])
        self.assertFalse(can_use_metadata(options, r, a))

    def test_failed_stereo_run_uses_only_first_published_odometry(self):
        a, r = self.archive()
        d = fixture()
        (r / "run.json").write_text('{"completed":false}')
        (r / "rs_summary.json").write_text('{"row_delay_s":[1e-5, 1e-5]}')
        poses = r / "trajectory_imu.csv"
        poses.write_text(poses.read_text().splitlines()[0]+"\n")
        fields = "tx ty tz qx qy qz qw".split()
        rows = [["timestamp_ns", "session_id", *["odom_from_body_"+k for k in fields]]]
        for i in range(3, 13):
            rows.append([d.time[i], 1, *d.original[i].p, 0, 0, 0, 1])
        self.write(r / "online_poses.csv", rows)
        self.write(r / "imu_odometry.csv", [["timestamp_ns", "vbx", "vby", "vbz"],
                   *[[t + d.offset_ns, .2, 0, 0] for t in d.time]])
        self.write(r / "vislam.csv", [
            "timestamp_ns offset_ns gx gy gz bgx bgy bgz bax bay baz status".split(),
            [d.time[3], d.offset_ns, *G, 0, 0, 0, 0, 0, 0, "fused"],
            [d.time[12], d.offset_ns, *G, 0, 0, 0, 0, 0, 0, "visual_timeout"]])
        job = data.load(a, r)
        self.assertEqual(job.source, "online")
        self.assertEqual(job.info["mode"], "stereo")
        self.assertEqual(job.diagnostics["velocity_sources"]["odometry"], 10)
        self.assertEqual(job.original.count(None), 6)
        self.assertEqual(job.original[12].status, "visual_timeout")
        clipped = data.load(a, r, repair_status=["visual_timeout"])
        self.assertIsNone(clipped.original[12])
        self.assertIsNotNone(clipped.original[11])
        self.assertEqual(clipped.diagnostics["excluded"], 1)
        with self.assertRaisesRegex(ValueError, "camera mode conflicts"):
            data.load(a, r, mode="mono")
        out, _, _ = inertial.fill(job, 1.)
        for i in [0, 15]:
            np.testing.assert_allclose(out[i].p, d.original[i].p, atol=1.e-12)
        # Older runs can omit the velocity stream. Use adjacent selected
        # timestamps for differencing, even when the output is at camera rate.
        (r / "imu_odometry.csv").unlink()
        raw = sorted([*d.time, *(d.time[:-1] + STEP//2)])
        self.write(a / "cam0/data.csv", [[t, ""] for t in raw])
        raw_job = data.load(a, r, timeline="camera")
        self.assertEqual(raw_job.diagnostics["velocity_sources"]["finite_difference"], 10)
        np.testing.assert_allclose(raw_job.original[6].v, d.original[3].v, atol=1.e-12)
        (r / "online_poses.csv").unlink()
        with self.assertRaisesRegex(ValueError, "No metric body anchor"):
            data.load(a, r)
        local = data.load(a, r, source="local")
        self.assertEqual(local.diagnostics["world_frame"], "new_local")
        self.assertFalse(any(local.original))
        self.assertFalse(any(inertial.fill(local, 5.)[0]))
        self.write(r / "online_poses.csv", rows)
        with self.assertRaisesRegex(ValueError, "Metric poses exist"):
            data.load(a, r, source="local")

    def test_shared_and_held_out_alignment(self):
        d = fixture(100)
        d.dataset = self.root
        truth = self.root / "state_groundtruth_estimate0"
        truth.mkdir()
        rows = []
        for i, s in enumerate(d.original):
            s.p[1] = .3*np.sin(i*.1)
            rows.append([d.time[i], *s.p, 1., 0., 0., 0.])
        self.write(truth / "data.csv", rows)
        trial = list(d.original)
        for i in range(45):
            trial[i] = replace(d.original[i], p=d.original[i].p + [0., .1, 0.])
            d.original[i] = None
        score = metrics.evaluate(d, {"candidate": trial})["candidate"]
        self.assertAlmostEqual(score["shared"]["ate_cm"], 0.)
        self.assertAlmostEqual(score["added"]["ate_cm"], 10.)
        self.assertEqual(score["added"]["pairs_2s"], 5)
        d.selected = np.arange(100) % 2 == 0
        d.original = [s if keep else None for s, keep in zip(trial, d.selected)]
        paired = metrics.evaluate(d, {"original": d.original, "filled": trial})
        self.assertEqual(paired["original"]["all"]["pairs_2s"], 30)
        self.assertEqual(paired["filled"]["shared"]["pairs_2s"], 30)
        self.assertEqual(paired["filled"]["added"]["pairs_2s"], 0)
        d.original[2:] = [None]*98
        sparse = metrics.evaluate(d, {"original": d.original, "viba": trial})
        self.assertNotIn("ate_cm", sparse["original"]["all"])
        self.assertNotIn("shared", sparse["viba"])
        self.assertNotIn("added", sparse["viba"])
        self.assertEqual(sparse["viba"]["all"]["frames"], 100)
        self.assertIn("ate_cm", sparse["viba"]["all"])

    def test_batch_counts_failures_and_compares_paired_observations(self):
        import report_worldcode_completion as summary
        first = self.root / "batch"
        first.mkdir()
        (self.root / "completion_batch.json").write_text(json.dumps(
            dict(runs=str(first), options=["--viba", "--evaluate"])))
        for i, hand in enumerate(("lh", "rh", "rh")):
            name = f"{i:03d}_{hand}_mono"
            r = dict(id=i, name=f"trial_2026-10-{28+i}-00-00-00_x", mode="mono", hand=hand,
                     ok=i == 0)
            if i < 2:
                r.update(optimization="accepted" if i == 0 else "rejected", original_frames=48,
                         original_selected=60, filled_frames=60, remaining=0, added=12,
                         added_visual=0 if i else 12, source="terminal", filled_added_ate_cm=18.)
            if i == 0:
                r.update(viba_frames=60, viba_all_frames=59, viba_all_pairs_2s=18,
                         viba_all_ate_cm=.7, viba_all_rpe_2s_cm=.9, viba_added_ate_cm=1.)
            (first / (name+".metrics.json")).write_text('{"selected":60}')
            (self.root / (name+".completion.json")).write_text(json.dumps(r))
        rows = list(summary.collect(self.root))
        total = list(summary.groups(rows))[-1]
        self.assertEqual(total["records"], 3)
        self.assertEqual(total["failed"], 2)
        self.assertEqual(total["rejected"], 1)
        self.assertEqual(total["with_anchor"], 2)
        self.assertEqual(total["selected"], 180)
        self.assertEqual(total["meets_1_5cm"], 0)  # Missing one truth timestamp.
        self.assertEqual(total["added_ate_cm_improved"], 1)
        self.assertEqual(total["added_rpe_2s_cm_n"], 0)
        self.assertIsNone(total["viba_added_rpe_2s_cm_median"])
        self.assertEqual(total["usable_complete"], 1)  # Never use rejected IMU-only fallback.
        self.assertEqual(total["usable_meets_1_5cm"], 0)

    def test_complete_terminal_is_counted_without_claiming_viba(self):
        import report_worldcode_completion as summary
        (self.root / "completion_batch.json").write_text(json.dumps(
            dict(runs=str(self.root), options=["--recover", "--evaluate"])))
        row = dict(id=1, name="trial_2026-10-28-00-00-00_x", mode="mono", hand="lh",
                   ok=True, source="terminal", optimization="no_eligible_intervals",
                   remaining=0, original_selected=60, original_frames=60,
                   filled_frames=60, added=0, original_all_frames=60, original_all_pairs_2s=20,
                   original_all_ate_cm=.7, original_all_rpe_2s_cm=1.)
        path = self.root / "001_lh_mono.completion.json"
        path.write_text(json.dumps(row))
        total = summary.summarize(list(summary.collect(self.root)))
        self.assertEqual(total["accepted"], 0)
        self.assertEqual(total["unchanged_complete"], 1)
        self.assertEqual(total["meets_1_5cm"], 0)
        self.assertEqual(total["usable_meets_1_5cm"], 1)
        self.assertAlmostEqual(total["usable_ate_cm_median"], .7)
        row.update(original_frames=59, added=1)
        path.write_text(json.dumps(row))
        self.assertEqual(summary.summarize(list(summary.collect(self.root)))["usable_complete"], 0)

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("cv2", "yaml")),
                         "Optional offline image dependencies")
    def test_revisit_requires_independent_measured_matches(self):
        from vislam_completion.revisit import revisit
        from vislam_completion.tracks import Camera, Pixels, measure
        d = fixture(145)
        states = [replace(s, p=np.zeros(3), v=np.zeros(3)) for s in d.original]
        rng = np.random.RandomState(8)
        image = rng.randint(0, 255, (240, 320), dtype=np.uint8)
        cam = Camera.__new__(Camera)
        cam.k = np.array([[200., 0., 160.], [0., 200., 120.], [0., 0., 1.]])
        cam.d, cam.fisheye = np.zeros(4), True
        cam.width, cam.height = 320, 240
        cam.r, cam.p = np.eye(3), np.zeros(3)
        cam.delay, cam.shift = 2.e-5, 0.
        cam.mask = np.full(image.shape, 255, np.uint8)
        cam.read = lambda t: image
        xy = np.mgrid[48:276:24, 42:205:26].reshape(2, -1).T.astype(np.float32)
        ids = np.arange(len(xy))
        blocks = [measure(d, i, 0, cam, xy, ids) for i in (0, 6, 12)]
        blocks += [measure(d, i, 0, cam, xy+5, ids+len(xy)) for i in (120, 126, 132)]
        px = Pixels.concatenate(blocks)
        world = cam.unproject(np.vstack((xy, xy+5))) * rng.uniform(1., 3., (2*len(xy), 1))
        info = {}
        extra = revisit(d, [cam], states, px, world, px.track, info)
        self.assertEqual(set(extra.frame), {120, 126, 132})
        self.assertEqual(len(info["matches"]), 3)
        self.assertTrue((extra.track < len(xy)).all())
        # Tracking a point that is already in the target is not a loop.
        self.assertIsNone(revisit(d, [cam], states, px, world, px.track % len(xy), {}))
        # Nearby estimated poses without repeatable texture provide no factors.
        cam.read = lambda t: image if t < d.time[100] else np.zeros_like(image)
        self.assertIsNone(revisit(d, [cam], states, px, world, px.track, {}))

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("gtsam", "cv2", "yaml")),
                         "Optional offline VIBA dependencies")
    def test_joint_solve_measures_real_images(self):
        import cv2
        import yaml
        from vislam_completion.viba import check_gap_support, optimize
        weak = fixture(80)
        weak.original[1:70] = [None]*69
        info = {}
        self.assertFalse(check_gap_support(weak, 0, 80, dict.fromkeys(range(58), 40), info))
        self.assertGreater(info["longest_unsupported_s"], .5)
        self.assertEqual(info["reason"], "insufficient_gap_coverage")
        self.assertTrue(check_gap_support(weak, 0, 80, dict.fromkeys(range(68), 40), {}))
        a, r = self.archive()
        (a / "cam0/data").mkdir()
        camera = dict(intrinsics=[200., 200., 160., 120.], resolution=[320, 240],
                      distortion_coefficients=[0.]*4, distortion_model="radial-tangential",
                      camera_model="pinhole", T_BS={"data": np.eye(4).flatten().tolist()})
        (a / "cam0/sensor.yaml").write_text(yaml.safe_dump(camera))
        (a / "imu0/sensor.yaml").write_text(yaml.safe_dump(dict(
            gyroscope_noise_density=.005, accelerometer_noise_density=.01,
            gyroscope_random_walk=4.e-6, accelerometer_random_walk=.0002)))
        from vislam_completion.tracks import Camera
        (r / "rs_summary.json").write_text(
            '{"enabled":true,"row_delay_s":[0.0],"time_offset_s":[-0.003125017]}')
        adjusted = data.load(a, r, offset_s=-.002)
        self.assertAlmostEqual(Camera(adjusted, 0, np.eye(4)).shift, 0., places=13)
        d = data.load(a, r)
        scene = np.random.RandomState(4).randint(0, 255, (240, 340), dtype=np.uint8)
        for i in range(16):
            cv2.imwrite(str(a / "cam0/data" / f"{i}.png"), scene[:, i:i+320])
        filled, _, _ = inertial.fill(d, 1.)
        out, support, report = optimize(d, filled, "gaps", 60)
        self.assertEqual(report["status"], "accepted")
        self.assertGreaterEqual(support.get(0, 0), 10)
        self.assertEqual(out[0].status, "viba_visual")
        self.assertEqual(filled[0].status, "imu_backward")
        self.assertLess(np.linalg.norm(out[0].p), .002)
        self.assertGreater(report["windows"][0]["passes"][-1]["points"], 10)
        self.write(a / "imu0/data.csv", zip(d.imu.t[3:], *d.imu.x[3:].T))
        self.assertIsNone(inertial.fill(data.load(a, r), 1.)[0][0])
        edge = data.load(a, r, edge_hold_ms=15.)
        self.assertEqual(edge.diagnostics["held_ns_by_frame"], {"0": -13_125_017})
        seed, why, _ = inertial.fill(edge, 1.)
        refined, counts, diag = optimize(edge, seed, "gaps", 60)
        self.assertEqual(diag["status"], "accepted", diag)
        self.assertEqual(refined[0].status, "viba_visual")
        self.assertLess(np.linalg.norm(refined[0].p), .002)
        data.save_audit(self.root / "edge.csv", edge, seed, refined, why, counts)
        self.assertEqual(data.rows(self.root / "edge.csv")[0]["imu_edge_hold_ns"], "-13125017")
        first = list(d.original)
        first[12:] = [None]*4
        first[11] = replace(first[11], p=np.array([1.25, 0., 0.]))
        failed = replace(d, original=first, source="online")
        trial, _, _ = inertial.fill(failed, 1.)
        recovered, _, diag = optimize(failed, trial, "gaps", 60, refit_tail_s=.15)
        self.assertEqual(diag["released_tail"]["frames"], 3)
        self.assertEqual(recovered[11].status, "viba_refit")
        self.assertEqual(recovered[15].status, "viba_visual")
        self.assertAlmostEqual(recovered[15].p[0], .15, delta=.003)
        self.assertEqual(trial[11].p[0], 1.25)
        self.assertEqual(failed.original[11].p[0], 1.25)
        # A nominal scene depth must never supply missing monocular scale.
        unchanged, _, diag = optimize(failed, trial, "all", 60, reinitialize=True)
        self.assertEqual(diag["status"], "rejected")
        self.assertEqual(diag["windows"][0]["reason"], "insufficient_acceleration_variation")
        self.assertIs(unchanged[15], trial[15])
        for f in (a / "cam0/data").glob("*.png"):
            cv2.imwrite(str(f), np.zeros((240, 320), np.uint8))
        unchanged, _, report = optimize(d, filled, "gaps", 60)
        self.assertEqual(report["status"], "rejected")
        self.assertIs(unchanged[0], filled[0])

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("gtsam", "cv2", "yaml")),
                         "Optional offline VIBA dependencies")
    def test_reinitialization_pins_heading_in_the_reference_body(self):
        from vislam_completion.bootstrap import gauge_noise, local_origin
        d = fixture()
        d.calibration = {}
        d.imu.x[:, 3:] = [0., 0., 9.81]
        anchor = local_origin(d)
        # The antiparallel case has no well-defined cross product axis.
        np.testing.assert_allclose(anchor.r @ d.imu.x[0, 3:], -G, atol=1.e-12)
        anchor.r = inertial.exp(np.array([.55, -.7, .8]))
        cov = gauge_noise(anchor, G).covariance()
        axis = anchor.r.T @ G / np.linalg.norm(G)
        np.testing.assert_allclose(cov[:3, :3] @ axis, .0005**2*axis, atol=1.e-12)
        tangent = np.cross(axis, [1., 0., 0.])
        np.testing.assert_allclose(cov[:3, :3] @ tangent, .018**2*tangent, atol=1.e-12)
        np.testing.assert_allclose(cov[3:, 3:], np.eye(3)*.0005**2, atol=1.e-12)

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("gtsam", "cv2", "yaml")),
                         "Optional offline VIBA dependencies")
    def test_reinitialize_uses_motion_and_replaces_corrupted_velocities(self):
        import cv2
        import yaml
        from vislam_completion.viba import optimize
        a, r = self.archive()
        (a / "cam0/data").mkdir()
        camera = dict(intrinsics=[200., 200., 160., 120.], resolution=[320, 240],
                      distortion_coefficients=[0.]*4, distortion_model="radial-tangential",
                      camera_model="pinhole", T_BS={"data": np.eye(4).flatten().tolist()})
        (a / "cam0/sensor.yaml").write_text(yaml.safe_dump(camera))
        (a / "imu0/sensor.yaml").write_text(yaml.safe_dump(dict(
            gyroscope_noise_density=.005, accelerometer_noise_density=.01,
            gyroscope_random_walk=4.e-6, accelerometer_random_walk=.0002)))
        d = data.load(a, r, mode="mono")
        scene = np.random.RandomState(13).randint(0, 255, (240, 370), dtype=np.uint8)
        t = (d.time - d.time[0])*1.e-9
        pos = .23*t + .016*(1.-np.cos(11.*t))
        u = (d.imu.t - d.time[0] - d.offset_ns)*1.e-9
        d.imu.x[:, 3] = .016*121*np.cos(11.*u)
        for i, x in enumerate(pos):
            # The textured wall is 1.25 m from the camera, distinct from
            # the nominal range in the optical flow initialization.
            shift = np.array([[1., 0., -200.*x/1.25], [0., 1., 0.]])
            image = cv2.warpAffine(scene, shift, (320, 240), flags=cv2.INTER_CUBIC)
            cv2.imwrite(str(a / "cam0/data" / f"{i}.png"), image)
        states = [replace(d.original[2], p=np.array([x, 0., 0.]),
                          v=np.array([1.75, -.4, 0.])) if 2 <= i < 10 else None
                  for i, x in enumerate(pos)]
        job = replace(d, source="online", original=states)
        filled, _, _ = inertial.fill(job, 1.)
        result, counts, info = optimize(job, filled, "all", 90, revisit_enabled=True,
                                        reinitialize=True)
        self.assertEqual(info["status"], "accepted", info)
        self.assertEqual(info["optimized_frames"], 16)
        self.assertEqual(info["revisit_inliers"], 0)
        self.assertEqual(info["windows"][0]["passes"][-1]["reason"], "no_verified_revisit")
        self.assertGreaterEqual(counts.get(15, 0), 10)
        self.assertEqual(result[9].status, "viba_refit")
        self.assertEqual(result[15].status, "viba_visual")
        self.assertAlmostEqual(result[15].p[0], pos[-1], delta=.03)
        self.assertGreater(filled[15].p[0], pos[-1]+.3)
        self.assertEqual(states[9].v[0], 1.75)
        empty = replace(d, source="local", original=[None]*len(pos))
        local, _, status = optimize(empty, empty.original, "all", 90)
        self.assertEqual(status["status"], "accepted", status)
        self.assertTrue(all(s.status == "viba_visual" for s in local))
        self.assertAlmostEqual(local[-1].p[0], pos[-1], delta=.03)
        self.assertEqual(metrics.coverage(empty, local)["added_visual"], len(pos))
        self.assertFalse(any(empty.original))
        gt = a / "state_groundtruth_estimate0"
        gt.mkdir()
        self.write(gt / "data.csv", [[stamp, x, 0., 0., 1., 0., 0., 0.]
                                     for stamp, x in zip(d.time, pos)])
        error = metrics.evaluate(empty, {"viba": local})
        self.assertEqual(set(error["viba"]), {"all"})
        self.assertEqual(error["viba"]["all"]["frames"], 16)
        self.assertLess(error["viba"]["all"]["ate_cm"], 2.)
        empty.sessions[5:] = 2
        with self.assertRaisesRegex(ValueError, "continuous camera"):
            optimize(empty, empty.original, "all", 90)


if __name__ == "__main__":
    unittest.main()
