"""Causal median decisions, component isolation and real VI recovery."""
from copy import deepcopy
from pathlib import Path
import argparse
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import online_rig as online
import rig_components as parts
import rig_consensus as controller
import rig_statistics as stats
import rig_options
import rig_status
import rig_holdout
import rig_calibration as rc
from online_rig_test import identity, fixtures


KEYS = ("1.rotation", "1.direction", "1.length")
ALL = ",".join(KEYS)


def block(i, n=60):
    start = int(i*n*1.e9/15)
    t = np.arange(n)/15.
    raw = np.arange(int(np.ceil(t[-1]*200.))+2)*.005
    phase = .25*np.sin(i*.43)
    gyro = np.c_[.9*np.sin(raw*5+phase), .6*np.cos(raw*7), .45*np.sin(raw*8)]
    accel = np.c_[1.9*np.sin(raw*9), 1.8*np.cos(raw*6+phase), 9.8+np.sin(raw*8)]
    return dict(t=t, raw_t=raw, gyro=gyro, accel=accel,
                start_ns=start, end_ns=start+int(1.e9*raw[-1]))


def tracks(i, n=60):
    w = block(i, n)
    f, ids = np.indices((n, 40)).reshape(2, -1)
    xy = np.random.default_rng(i).uniform(-.5, .5, size=(len(f), 2))
    rays = np.c_[xy, np.sqrt(1.-np.sum(xy**2, axis=1))]
    for k in range(3):
        w[f"obs{k}"] = np.c_[f, ids, np.zeros(len(f)), rays]
    return w


def fitted(active, angle=.3, direction=1., length=1., noise=1.e-5):
    centres = dict(zip(KEYS, ([angle, 0., 0.], [0., direction, 0.], [length])))
    measured = stats.compose(active, centres, KEYS)
    dx = np.zeros(18)
    dx[6] = np.deg2rad(angle)
    dx[9:12] = measured[1, :3, 3]-active[1, :3, 3]
    h = np.eye(18)/noise**2
    return dict(delta=dx.tolist(), info=h.tolist(), rhs=(h @ dx).tolist(),
                motion_m=.4, observations=[1600]*3)


def span(i):
    return dict(start_ns=4_000_000_000*i, end_ns=4_000_000_000*i+3_950_000_000, source="live")


class RollingStatistics(unittest.TestCase):
    def setUp(self):
        self.active = np.array(identity()["reference"])
        self.config = stats.rolling_policy(ALL)

    def summarise(self, angles, config=None, **kwargs):
        history = [stats.measurement(fitted(self.active, a, **kwargs), self.active, span(i))
                   for i, a in enumerate(angles)]
        return stats.statistics(history, self.active, self.active, config or self.config)

    def test_chart_reconstruction_and_masks(self):
        a = self.active
        a[1, :3, :3] = Rotation.from_euler("x", 179.9, degrees=True).as_matrix()
        a[1, :3, 3] = [.045, .004, -.009]
        row = fitted(a)
        values = stats.measurement(row, a, span(0))["values"]
        offsets = {k: v["value"] for k, v in values.items()}
        np.testing.assert_allclose(stats.compose(a, offsets, KEYS), rc.change(a, row["delta"]), atol=1.e-13)
        for mask in range(8):
            selected = [key for i, key in enumerate(KEYS) if mask & (1 << i)]
            result = stats.compose(a, offsets, selected)
            np.testing.assert_array_equal(result[[0, 2]], a[[0, 2]])
            for kind in parts.KINDS:
                if "1."+kind not in selected:
                    self.assertLess(parts.distance(a[1], result[1], kind), 1.e-11)
        # Absolute orientation crosses the 180-degree branch. The update stays local.
        centre = self.summarise([.18, .2, .22]*6)["1.rotation"]["centre"]
        np.testing.assert_allclose(centre, [.2, 0., 0.], atol=1.e-6)

    def test_observability_is_not_shared(self):
        r = fitted(self.active, direction=0.)
        r["info"][9][9] = 0.
        item = stats.measurement(r, self.active, span(0))
        self.assertNotIn("1.length", item["values"])
        self.assertIn("1.direction", item["values"])
        self.assertIn("1.rotation", item["values"])
        weak = self.summarise([.35]*24, noise=.01)["1.rotation"]
        self.assertNotIn("centre", weak)
        self.assertFalse(weak["ready"])

    def test_prior_cannot_create_confidence(self):
        history = []
        for i in range(24):
            r = fitted(self.active, direction=0.)
            r["rhs"][9] += .002*r["info"][9][9]
            history.append(stats.measurement(r, self.active, span(i)))
        summary = stats.statistics(history, self.active, self.active, self.config)
        self.assertTrue(summary["1.rotation"]["ready"])
        self.assertEqual(summary["1.length"]["reasons"], ["unobservable"])

    def test_robust_median_and_independent_blocks(self):
        result = self.summarise([.3, .301, .299, .3, -1.6]*4)["1.rotation"]
        self.assertTrue(result["ready"], result)
        self.assertAlmostEqual(result["centre"][0], .3, places=4)
        self.assertEqual(result["blocks"], 6)
        self.assertEqual(result["inliers"], 16)
        self.assertTrue(result["uncertainty"] >= result["influence"])
        mixed = self.summarise([.2]*12+[.6]*12)["1.rotation"]
        self.assertFalse(mixed["ready"])
        self.assertIn("temporal_drift", mixed["reasons"])

    def test_high_confidence_and_plateau_are_separate_paths(self):
        tight = self.summarise([.28]*12)["1.rotation"]
        self.assertEqual(tight["trace"], 1)
        self.assertEqual(tight["confidence"], "high")
        self.assertTrue(tight["ready"])
        # More noise needs a plateau, even with identical per-window values.
        noisy = dict(noise=.0017)
        pending = self.summarise([.32]*12, **noisy)["1.rotation"]
        self.assertIn("waiting_for_plateau", pending["reasons"])
        stable = self.summarise([.32]*14, **noisy)["1.rotation"]
        self.assertEqual(stable["confidence"], "stable")
        self.assertTrue(stable["ready"])

    def test_tiny_and_overlarge_changes_do_not_publish(self):
        tiny = self.summarise([.04]*16, direction=.07, length=.04)
        for key in KEYS:
            self.assertEqual(tiny[key]["confidence"], "high")
            self.assertIn("near_current", tiny[key]["reasons"])
        unsafe = self.summarise([1.1]*16, direction=4., length=-2.5)
        for key in KEYS:
            self.assertIn("large_step", unsafe[key]["reasons"])
        noisy = self.summarise([.16]*14, noise=.0021)["1.rotation"]
        self.assertIn("not_distinct", noisy["reasons"])
        self.assertGreater(noisy["threshold"], noisy["step"])

    def test_policy_options_and_duration(self):
        parser = argparse.ArgumentParser()
        rig_options.add_options(parser)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"rig.json"
            new = rig_options.resolve(parser.parse_args([]), path)
            self.assertEqual(new["window_frames"], 60)
            self.assertEqual(new["fit_windows"], 12)
            args = parser.parse_args(["--window-frames", "75", "--min-direction-mm", ".8",
                                      "--update-components", "2.direction,1.length"])
            with self.assertRaises(ValueError):
                rig_options.resolve(parser.parse_args(["--online-method", "batch", "--allow-motion-pause"]), path)
            custom = rig_options.resolve(args, path)
            self.assertEqual(custom["minimum"]["direction"], .8)
            paused = rig_options.resolve(parser.parse_args(["--allow-motion-pause",
                                                           "--baseline-test", "metric"]), path)
            self.assertTrue(paused["allow_motion_pause"])
            self.assertEqual(paused["baseline_test"], "metric")
            stats.check_policy(paused)
            e = online.OnlineRig(identity(), -12., config=custom, path=path)
            self.assertEqual(e.process(tracks(0))["reason"], "window_duration")
            self.assertEqual(rig_options.resolve(parser.parse_args([]), path), custom)
            with self.assertRaises(ValueError):
                rig_options.resolve(parser.parse_args(["--window-frames", "60"]), path)
            for flags in [["--online-method", "batch", "--window-frames", "75"],
                          ["--stable-windows", "1"], ["--min-length-mm", "nan"],
                          ["--window-frames", "100"], ["--history-windows", "11"],
                          ["--baseline-test", "unsafe"], ["--allow-motion-pause", "--gain-pct", "50"]]:
                with self.assertRaises(ValueError):
                    rig_options.resolve(parser.parse_args(flags), path.parent/"fresh.json")


class Publication(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"rig.json"
        self.responses = {}
        self.angle = .3
        self.length = 1.
        self.fail_current = False
        self.audit_sigma = .005
        self.seen = []
        solver = patch.object(online, "solve", side_effect=self.simulated)
        self.addCleanup(solver.stop)
        self.solve = solver.start()

    def simulated(self, data, active, noise, trials, *, independent=False):
        self.assertTrue(independent)
        self.seen.append(active.copy())
        fit = fitted(active, angle=self.angle, length=self.length)
        if self.fail_current and trials:
            return dict(fit, current=None, trials={}, failures={"current": "iteration limit"})
        # Each synthetic component removes ten percent of the original cost.
        losses = {k: self.responses.get(k, [100.-10.*len(k.split("+"))]*5) for k in trials}
        audit = dict(scale_sigma=self.audit_sigma)
        for k in (1, 2):
            profiles = {}
            for name in rig_holdout._variants(active, trials, k):
                n = 0 if name == "current" else len(name.split("+"))
                v = 10.-n
                profiles[name] = dict(median_mrad=v, p90_mrad=2*v, bias_log=.01*v, abs_log=.01*v)
            audit[str(k)] = dict(profiles=profiles, count=180, frames=15, points=25)
        return dict(fit, current=[100.]*5, trials=losses, failures={}, holdout=audit)

    def engine(self, selected=ALL, **kwargs):
        config = stats.rolling_policy(selected, **kwargs)
        return online.OnlineRig(identity(), -12., config=config, path=self.path)

    def feed(self, engine, begin, end):
        for i in range(begin, end):
            event = engine.process(tracks(i))
        return event

    def test_frozen_geometry_live_statistics_and_reboot(self):
        e = self.engine()
        first = self.feed(e, 0, 12)
        self.assertEqual(first["action"], "freeze")
        self.assertTrue(all(not call.args[3] for call in self.solve.call_args_list))
        self.angle = .315
        check = self.feed(e, 12, 14)
        self.assertEqual(check["action"], "check")
        self.assertEqual(check["candidate"], first["candidate"])
        self.assertEqual(check["statistics"]["1.rotation"]["samples"], 14)
        self.assertEqual(len(e.state["pending"]["fit"]), 12)
        self.assertEqual(len(e.state["fit"]), 14)
        calls = self.solve.call_args_list
        self.assertEqual(len(calls[-1].args[3]), 7)
        for group, trial in calls[-1].args[3].items():
            np.testing.assert_array_equal(trial, calls[-2].args[3][group])
        resumed = online.OnlineRig(identity(), -12., path=self.path)
        passed = resumed.process(tracks(14))
        self.assertEqual(passed["selected"], list(KEYS))
        self.assertEqual(passed["action"], "update")
        self.assertEqual(len(resumed.state["fit"]), 0)
        expected = calls[-1].args[3]["+".join(KEYS)]
        np.testing.assert_array_equal(resumed.snapshot()[1], expected)
        new_epoch = resumed.process(tracks(15))
        self.assertEqual(new_epoch["samples"], 1)
        np.testing.assert_array_equal(self.seen[-1], expected)
        prior = self.engine()
        self.assertEqual(prior.snapshot()[0], 1)
        calib = fixtures.fixture()
        before = deepcopy(calib)
        working = rc.for_session(prior.state, calib, "left-hand", "worldcode_wrist_next",
                                 prior.state["through_ns"]+1, 19.02)
        self.assertEqual(calib, before)
        self.assertEqual(calib["sensors"]["imu"], working["sensors"]["imu"])
        np.testing.assert_allclose(rc.reference(working, "left-hand")["reference"],
                                   expected, atol=1.e-12)

    def test_status_reports_live_progress_and_resets_on_publication(self):
        engine = self.engine("1.rotation")
        self.feed(engine, 0, 14)
        before = self.path.read_bytes()
        progress = rig_status.describe(online.read(self.path))
        self.assertEqual(progress["checks"], 2)
        self.assertEqual(progress["trials"]["1.rotation"]["streak"], 2)
        self.assertFalse(progress["components"]["1.length"]["enabled"])
        self.assertAlmostEqual(progress["components"]["1.rotation"]["frozen"][0], .3)
        self.assertEqual(self.path.read_bytes(), before)
        report = rig_status.describe(engine.state)
        report["components"]["1.rotation"]["frozen"][0] = 9.
        report["policy"]["enabled"].clear()
        event = engine.process(tracks(14))
        self.assertEqual(event["action"], "update")
        self.assertAlmostEqual(event["candidate"]["1.rotation"][0], .3)
        status = rig_status.describe(online.read(self.path))
        self.assertEqual(status["version"], 1)
        self.assertEqual(status["checks"], 0)
        self.assertFalse(status["trials"])
        self.assertEqual(status["last_publication"], event["candidate"])
        self.assertAlmostEqual(status["components"]["1.rotation"]["factory_distance"], .3)
        self.assertEqual(status["components"]["1.rotation"]["statistics"]["samples"], 0)
        broken = online.read(self.path)
        broken["active"][1][0][0] += .01
        with self.assertRaises(ValueError):
            rig_status.describe(broken)

    def test_status_distinguishes_monitor_from_write_permission(self):
        engine = self.engine("none")
        self.feed(engine, 0, 15)
        status = rig_status.describe(online.read(self.path))
        self.assertEqual(status["last_action"], "monitor_pass")
        self.assertEqual(status["version"], 0)
        self.assertFalse(status["last_publication"])
        self.assertFalse(any(row["enabled"] for row in status["components"].values()))
        self.assertTrue(status["components"]["1.length"]["statistics"]["ready"])

    def test_no_free_ride_for_length(self):
        self.responses = {"1.rotation": [70.]*5, "1.length": [101.]*5, "1.rotation+1.length": [69.]*5}
        e = self.engine("1.rotation,1.length")
        r = self.feed(e, 0, 15)
        self.assertEqual(r["selected"], ["1.rotation"])
        self.assertEqual(r["scores"]["1.rotation+1.length"]["reason"], "unsupported_component")
        np.testing.assert_array_equal(e.snapshot()[1][:, :3, 3], np.array(identity()["reference"])[:, :3, 3])

    def test_bad_joint_geometry_cannot_be_assembled_from_individual_wins(self):
        self.responses = {"1.rotation": [70.]*5, "1.length": [85.]*5,
                          "1.rotation+1.length": [120., 40., 40., 40., 40.]}
        e = self.engine("1.rotation,1.length")
        r = self.feed(e, 0, 15)
        self.assertEqual(r["scores"]["1.rotation+1.length"]["reason"], "sensor_regression")
        self.assertEqual(r["selected"], ["1.rotation"])

    def test_single_can_outperform_joint_even_if_all_pairs_are_worse(self):
        self.responses = {"1.rotation": [60.]*5}
        e = self.engine()
        r = self.feed(e, 0, 15)
        self.assertEqual(r["selected"], ["1.rotation"])
        self.assertEqual(r["scores"]["+".join(KEYS)]["reason"], "better_subset")

    def test_missing_profile_interrupts_streak_but_keeps_good_fit(self):
        e = self.engine("1.rotation")
        self.feed(e, 0, 14)
        self.fail_current = True
        r = e.process(tracks(14))
        self.assertEqual(r["samples"], 15)
        self.assertEqual(r["streak"]["1.rotation"], 0)
        self.fail_current = False
        r = self.feed(e, 15, 17)
        self.assertEqual(r["streak"]["1.rotation"], 2)
        r = e.process(dict(tracks(17), interrupted=True))
        self.assertEqual(r["streak"]["1.rotation"], 1)
        w = tracks(18)
        w["gyro"] *= 0
        self.assertEqual(e.process(w)["streak"]["1.rotation"], 0)
        self.assertEqual(e.snapshot()[0], 0)

    def test_primary_scale_and_radial_resolution_are_mandatory(self):
        e = self.engine("1.length")
        self.feed(e, 0, 12)
        self.audit_sigma = .06
        r = e.process(tracks(12))
        self.assertEqual(r["scores"]["1.length"]["reason"], "weak_primary_scale")
        self.audit_sigma = .03
        r = e.process(tracks(13))
        self.assertEqual(r["scores"]["1.length"]["reason"], "unresolved_length")
        self.audit_sigma = .01
        self.assertEqual(self.feed(e, 14, 17)["selected"], ["1.length"])

    def test_loading_or_mutating_an_event_cannot_change_the_candidate(self):
        config = stats.rolling_policy("1.rotation")
        ident = identity()
        e = online.OnlineRig(ident, -12., config=config, path=self.path)
        config["enabled"].clear()
        ident["reference"][0][0][0] = 4.
        r = self.feed(e, 0, 12)
        r["candidate"]["1.rotation"][0] = .7
        r["observation"]["1.rotation"]["sigma"] = 30.
        r["statistics"]["1.rotation"]["centre"][0] = .6
        self.assertAlmostEqual(e.state["pending"]["centres"]["1.rotation"][0], .3)
        self.assertLess(e.state["fit"][-1]["values"]["1.rotation"]["sigma"], .1)
        self.assertEqual(self.feed(e, 12, 15)["action"], "update")
        self.assertEqual(self.engine("1.rotation").snapshot()[0], 1)

    def test_time_gap_without_explicit_drop_breaks_streak(self):
        e = self.engine("1.rotation")
        self.feed(e, 0, 14)
        r = e.process(tracks(15))
        self.assertEqual(r["streak"]["1.rotation"], 1)
        self.assertEqual(e.snapshot()[0], 0)

    def test_motion_pause_requires_extra_strong_win_and_verified_imu(self):
        e = self.engine("1.rotation", allow_motion_pause=True)
        self.responses = {"1.rotation": [80.]*5}
        self.feed(e, 0, 14)
        w = tracks(14)
        w["gyro"] *= 0.
        self.assertTrue(e.process(w)["motion_pause"])
        self.assertEqual(e.process(tracks(15))["streak"]["1.rotation"], 1)
        self.assertEqual(e.snapshot()[0], 0)
        resumed = online.OnlineRig(identity(), -12., path=self.path)
        r = resumed.process(tracks(16))
        self.assertEqual(r["action"], "update")
        self.assertEqual(r["validation"], "motion_pause")
        self.assertEqual(r["streak"]["1.rotation"], 2)
        proof = resumed.state["updates"][0]
        self.assertEqual(len(proof["checks"]), 5)
        self.assertEqual(online.OnlineRig(identity(), -12., path=self.path).snapshot()[0], 1)
        for cause in ("overload", "excitation", "gain", "policy"):
            invalid = deepcopy(resumed.state)
            history = invalid["updates"][0]["checks"]
            if cause == "overload":
                history[2]["interrupted"] = True
            elif cause == "excitation":
                history[2]["pause"].update(gyro_rms=.5, multi_axis=.25, accel_span=3.)
            elif cause == "gain":
                history[3]["trials"]["1.rotation"] = [94.]*5
            else:
                invalid["policy"].pop("allow_motion_pause")
            with self.assertRaises(ValueError):
                online.verify(invalid, identity(), -12., 19.02, invalid["policy"])

    def test_motion_pause_never_bridges_excess_motion_or_borderline_gain(self):
        for mode in ("ordinary", "weak_gain", "lost", "current", "excessive", "unsupported", "second"):
            with self.subTest(mode=mode):
                self.responses = {"1.rotation": [80.]*5}
                self.path = self.path.with_name(mode+".json")
                e = self.engine("1.rotation", allow_motion_pause=mode != "ordinary")
                self.feed(e, 0, 14)
                w = tracks(14)
                w["gyro"] *= 0.
                if mode == "lost":
                    w["interrupted"] = True
                elif mode == "current":
                    w = tracks(14)
                    self.fail_current = True
                elif mode == "excessive":
                    w["gyro"][0] = 8.
                elif mode == "unsupported":
                    w["failure"] = "weak_rotation"   # No measured IMU gate.
                e.process(w)
                self.fail_current = False
                if mode == "weak_gain":
                    self.responses = {"1.rotation": [92.]*5}
                v = tracks(15)
                if mode == "second":
                    v["gyro"] *= 0.
                e.process(v)
                e.process(tracks(16))
                self.assertEqual(e.snapshot()[0], 0)

    def test_drift_vetoes_improving_candidate(self):
        e = self.engine("1.rotation")
        self.feed(e, 0, 12)
        self.angle = -.3
        r = self.feed(e, 12, 14)
        self.assertEqual(r["scores"]["1.rotation"]["reason"], "median_changed")
        self.assertTrue(r["expired"])
        self.assertIsNone(e.state["pending"])
        self.assertEqual(e.snapshot()[0], 0)
        self.assertEqual(len(e.state["fit"]), 14)

    def test_shadow_bounded_history_and_expiry(self):
        e = self.engine("none", history_windows=12)
        r = self.feed(e, 0, 15)
        self.assertEqual(r["action"], "monitor_pass")
        self.assertEqual(e.snapshot()[0], 0)
        self.assertEqual(r["samples"], 12)
        self.assertEqual(len(e.state["fit"]), 14)
        e.process(tracks(15))
        r = e.process(tracks(180))
        self.assertTrue(r["expired"])
        self.assertEqual(r["samples"], 1)
        self.assertIsNone(e.state["pending"])

    def test_failed_holdouts_keep_rolling_and_can_recover(self):
        self.responses = {"1.rotation": [99.]*5}
        e = self.engine("1.rotation")
        r = self.feed(e, 0, 21)
        self.assertTrue(r["expired"])
        self.assertEqual(r["samples"], 21)
        self.assertIsNone(e.state["pending"])
        self.responses = {}
        self.assertEqual(e.process(tracks(21))["action"], "freeze")
        accepted = self.feed(e, 22, 25)
        self.assertEqual(accepted["action"], "update")
        self.assertEqual(len(e.state["updates"][0]["fit"]), 22)

    def test_saved_proof_must_replay_and_respect_the_mask(self):
        e = self.engine()
        self.feed(e, 0, 15)
        for key in ("mask", "cherry_pick", "cost", "centre", "stale", "observation", "holdout", "overlap"):
            corrupt = deepcopy(e.state)
            proof = corrupt["updates"][0]
            check = proof["checks"][-1]
            if key == "mask":
                corrupt["policy"] = stats.rolling_policy("1.rotation")
            elif key == "cherry_pick":
                proof["selected"] = ["1.length"]
            elif key == "cost":
                check["trials"]["+".join(KEYS)] = [100.]*5
            elif key == "holdout":
                check["holdout"]["scale_sigma"] = .25
            elif key == "centre":
                proof["centres"]["1.rotation"][0] = .9
            elif key == "stale":
                check["end_ns"] += controller.VERIFY_NS
            elif key == "observation":
                check["sample"]["values"]["1.length"]["sigma"] = -1
            else:
                check["start_ns"] = proof["fit"][0]["end_ns"]
            with self.assertRaises(ValueError):
                online.verify(corrupt, identity(), -12., 19.02, corrupt["policy"])
        with self.assertRaises(ValueError):
            e.process(tracks(14))


class HoldoutQuality(unittest.TestCase):
    def test_profile_improvement_cannot_override_a_bad_holdout(self):
        key = "1.rotation"
        centres = {key: [.3, 0., 0.]}
        active = np.array(identity()["reference"])
        old = dict(median_mrad=5., p90_mrad=8., bias_log=-.02, abs_log=.03)
        new = dict(median_mrad=4., p90_mrad=7., bias_log=.01, abs_log=.02)
        edge = dict(count=500, points=50, frames=25, profiles={"current": old, key: new})
        report = {"scale_sigma": .015, "1": edge}

        def decision():
            return rig_holdout.assess(report, [key], centres, {}, active, 5.)

        self.assertIsNone(decision())
        new["p90_mrad"] = 9.
        self.assertEqual(decision(), "holdout_projection")
        new.update(p90_mrad=6., bias_log=-.05)
        self.assertEqual(decision(), "holdout_depth_regression")
        new["bias_log"] = .01
        edge["points"] = 10
        self.assertEqual(decision(), "weak_holdout_tracks")
        report["scale_sigma"] = float("nan")
        with self.assertRaises(ValueError):
            decision()
        report.clear()
        self.assertEqual(decision(), "missing_primary_map")

    def test_metric_baseline_requires_paired_evidence_and_lower_total(self):
        active = np.array(identity()["reference"])
        key = "1.length"
        before = [100.]*5
        after = [99., 99., 100., 86., 100.]
        trial = dict(median_mrad=3., p90_mrad=5., bias_log=.01, abs_log=.015,
                     paired={key: dict(angle=20, depth=19)})
        old = dict(median_mrad=4., p90_mrad=7., bias_log=.04, abs_log=.04)
        edge = dict(count=250, points=25, frames=20, profiles={"current": old, key: trial})
        report = {"scale_sigma": .01, "1": edge}
        evidence = dict(current=before, trials={key: after}, holdout=report)
        summary = {key: dict(centre=[1.5], ready=True, uncertainty=.08)}

        def decision(mode="metric"):
            config = stats.rolling_policy(key, baseline_test=mode)
            return controller._scores({key: [1.5]}, evidence, summary, config, active)[key]

        self.assertEqual(decision("joint")["reason"], "insufficient_gain")
        self.assertIsNone(decision()["reason"])
        self.assertAlmostEqual(decision()["baseline_evidence"][key]["gain_pct"], 14.)
        trial["paired"][key]["depth"] = 18
        self.assertTrue(decision()["reason"])
        trial["paired"][key]["depth"] = 19
        trial["abs_log"] = .035
        self.assertTrue(decision()["reason"])
        trial["abs_log"] = .015
        trial["p90_mrad"] = 6.9
        self.assertTrue(decision()["reason"])
        trial["p90_mrad"] = 5.
        after[2] = 106.
        self.assertTrue(decision()["reason"])
        after[:] = [104., 104., 104., 92., 104.]
        self.assertTrue(decision()["reason"])
        after[:] = [100., 100., 100., 98., 100.]
        self.assertTrue(decision()["reason"])

    def test_targeted_direction_can_never_justify_a_rotation(self):
        key = "1.direction"
        before = [100.]*5
        after = [94., 94., 100., 100., 100.]
        old = dict(median_mrad=4., p90_mrad=6., bias_log=.04, abs_log=.04)
        trial = dict(median_mrad=3., p90_mrad=5., bias_log=.01, abs_log=.015,
                     paired={key: dict(angle=25, depth=5)})
        edge = dict(count=250, points=25, frames=20, profiles={"current": old, key: trial})
        report = {"scale_sigma": .01, "1": edge}
        ok = rig_holdout.baseline_evidence(report, [key], [key], before, after, 5.)
        self.assertAlmostEqual(ok[key]["gain_pct"], 6.)
        for wrong in ["1.rotation", "2.length", "2.direction"]:
            self.assertIsNone(rig_holdout.baseline_evidence(
                report, [wrong, key], [wrong, key], before, after, 5.))

    def test_all_subsets_per_edge_and_joint_controls(self):
        groups = controller.controls(parts.KEYS)
        self.assertEqual(len(groups), 21)
        for k in parts.KEYS:
            self.assertIn("+".join(v for v in parts.KEYS if v != k), groups)
        self.assertIn("2.rotation+2.length", groups)
        self.assertIn("1.direction+1.length", groups)
        self.assertIn("+".join(parts.KEYS), groups)

    def test_clock_boundary_cannot_be_relabelled(self):
        w = tracks(0)
        stamps = np.tile(np.rint(w["t"]*1.e9).astype("int64")[:, None], (1, 3))
        w["stamps"] = stamps + 12_000_000
        w["end_ns"] = max(w["end_ns"], int(w["stamps"][-1, 0]))
        self.assertIsNone(online.motion_gate(w, {}, 60, -12.))
        e = online.OnlineRig(identity(), -12.)
        w.update(start_ns=w["start_ns"]+1_000_000_000, end_ns=w["end_ns"]+1_000_000_000)
        with patch.object(online, "solve") as solver:
            self.assertEqual(e.process(w)["reason"], "clock_mismatch")
            solver.assert_not_called()


class LiveInput(unittest.TestCase):
    def test_larger_window_and_frame_copy(self):
        e = online.OnlineRig(identity(), -12., config=stats.rolling_policy(window_frames=75))
        worker = online.LiveRig(e)
        self.addCleanup(worker.close)
        stamps = 1_000_000_000 + np.rint(np.arange(300)*1.e9/30).astype("int64")
        imu = np.arange(970_000_000, stamps[-1], 5_000_000)
        previous = 0
        im = np.zeros((2, 2), np.uint8)
        jobs = []
        with patch.object(e, "_prepare", side_effect=lambda block: block), \
                patch.object(e, "_integrate", side_effect=lambda span, prepared: prepared):
            for i, stamp in enumerate(stamps):
                im.fill(i % 256)
                end = np.searchsorted(imu, stamp, side="right")
                ns = imu[previous:end]
                a = np.zeros((len(ns), 3))
                previous = end
                f = worker.push([stamp, stamp-100, stamp+100], [im]*3, ns, a, a)
                if f:
                    jobs.append(f.result(timeout=3))
        self.assertEqual(len(jobs), 2)
        for j, w in enumerate(jobs):
            np.testing.assert_array_equal(w["stamps"][:, 0], stamps[j*150:j*150+150:2])
            self.assertEqual(w["images"][2][0][0, 0], j*150)
            self.assertGreater(w["raw_t"][-1], w["t"][-1])
            self.assertLess(w["raw_t"][0], 0.)
        self.assertLess(jobs[0]["end_ns"], jobs[1]["start_ns"])

    def test_slow_solver_keeps_order_and_bounds_both_queues(self):
        e = online.OnlineRig(identity(), -12.)
        worker = online.LiveRig(e)
        self.addCleanup(worker.close)
        blocked, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        ready = [threading.Event() for _ in range(8)]
        received = []

        def prepare(w):
            ready[w["i"]].set()
            return w["i"]

        def integrate(s, i):
            if not i:
                blocked.set()
                release.wait(5.)
            received.append(i)
            return s.get("interrupted", False)

        def submit(i):
            return worker._queue(dict(span(i), i=i))

        with patch.object(e, "_prepare", side_effect=prepare), \
                patch.object(e, "_integrate", side_effect=integrate):
            jobs = [submit(0)]
            self.assertTrue(blocked.wait(2.))
            for i in range(1, worker.max_windows):
                jobs.append(submit(i))
                self.assertTrue(ready[i].wait(2.))
            self.assertIsNone(submit(5))
            self.assertFalse(ready[5].is_set())
            release.set()
            self.assertFalse(any(f.result(timeout=3.) for f in jobs))
            self.assertTrue(submit(6).result(timeout=3.))
        self.assertEqual(worker.dropped, 1)
        self.assertEqual(received, [0, 1, 2, 3, 4, 6])

    def test_slow_tracker_drops_third_raw_block(self):
        e = online.OnlineRig(identity(), -12.)
        worker = online.LiveRig(e)
        self.addCleanup(worker.close)
        release = threading.Event()
        self.addCleanup(release.set)
        original = e._prepare

        def prepare(block):
            release.wait(5.)
            return original(block)

        with patch.object(e, "_prepare", side_effect=prepare):
            a, b = [worker._queue(dict(span(i), failure="unusable")) for i in range(2)]
            self.assertIsNone(worker._queue(dict(span(2), failure="unusable")))
            release.set()
            self.assertEqual(a.result(timeout=3.)["action"], "skip")
            self.assertEqual(b.result(timeout=3.)["action"], "skip")
        r = worker._queue(dict(span(3), failure="unusable")).result(timeout=3.)
        self.assertTrue(r["interrupted"])
        self.assertEqual(worker.dropped, 1)
        self.assertEqual(e.state["seen"], 3)


@unittest.skipUnless(fixtures.ROOT, "Optional Calib Sentinel numerical integration")
class NumericalRecovery(unittest.TestCase):
    def test_both_cameras_hold_back_pixels_from_the_primary_map(self):
        import rig_window as rw
        w = block(12)
        (_, obs, _), truth = fixtures.RigNumerics.problem(345, .85, w)
        for k, o in enumerate(obs):
            w[f"obs{k}"] = np.c_[o.frame, o.point, o.dt, o.bearing]
        centres = {"1.rotation": [.3, 0., 0.], "2.rotation": [.4, 0., 0.]}
        active = stats.compose(truth, centres, centres)
        noise = dict(GyroscopeNoiseDensity=.001, AccelerometerNoiseDensity=.03)
        primary = rw.primary_problem(w, active, noise)
        original = deepcopy(w)
        trials = {"1.rotation+2.rotation": truth}
        result = rig_holdout.evaluate(primary, w, active, trials)
        self.assertLess(result["scale_sigma"], .02)
        for k in ("1", "2"):
            row = result[k]
            self.assertGreater(row["count"], 100)
            self.assertGreater(row["points"], 20)
            self.assertLess(row["profiles"][k+".rotation"]["median_mrad"], 1.e-5)
            self.assertGreater(row["profiles"]["current"]["median_mrad"], .1)
        self.assertLess(result["2"]["count"], len(w["obs2"])/2)
        for k in w:
            np.testing.assert_array_equal(w[k], original[k])

    def test_full_ba_recovers_and_validates_three_changes_together(self):
        cfg = stats.rolling_policy(ALL, fit_windows=9)
        for i in range(14):
            w = block(i)
            (_, observations, _), truth = fixtures.RigNumerics.problem(333+i, .85, w)
            if not i:
                initial = truth.copy()
                initial[1, :3, :3] = truth[1, :3, :3] @ Rotation.from_euler("x", .3, degrees=True).as_matrix()
                shift = Rotation.from_euler("z", .0015/.047)
                initial[1, :3, 3] = shift.apply(truth[1, :3, 3])*(.0485/.047)
                model = dict(identity(), reference=initial.tolist(),
                             noise=dict(GyroscopeNoiseDensity=.001, AccelerometerNoiseDensity=.03))
                e = online.OnlineRig(model, -12., config=cfg)
            for k, obs in enumerate(observations):
                w[f"obs{k}"] = np.c_[obs.frame, obs.point, obs.dt, obs.bearing]
            r = e.process(w)
            self.assertNotEqual(r["action"], "skip", r)
        self.assertEqual(r["selected"], list(KEYS))
        self.assertEqual(r["action"], "update")
        version, result = e.snapshot()
        self.assertEqual(version, 1)
        np.testing.assert_array_equal(result[[0, 2]], initial[[0, 2]])
        for kind in parts.KINDS:
            self.assertLess(parts.distance(truth[1], result[1], kind), .03)
        online.verify(e.state, model, -12., 19.02, cfg)


if __name__ == "__main__":
    unittest.main()
