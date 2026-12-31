"""Large-rotation recovery, safety checks and numerical iSuit integration."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import online_rig as online
import rig_components as parts
import rig_rotation_trial
import rig_options
import rig_statistics as stats
import rig_status
import rig_stereo as stereo
from rolling_rig_test import block, fitted, fixtures, identity, tracks

KEY = stereo.KEY


def rotate(degrees):
    return Rotation.from_rotvec(np.deg2rad(degrees)).as_matrix()


def known_tracks(width=1.4):
    """Generate exact stereo intersections at different row times under pure rotation."""
    d = block(0)
    rig = np.array(identity()["reference"])
    rig[0, :3, :3] = rotate([17., -3., 5.])
    rig[0, :3, 3] = [.036, -.016, .01]
    rig[1, :3, :3] = rotate([2., -1., 3.])
    rig[1, :3, 3] = [.046, .003, -.002]
    rng = np.random.default_rng(600)
    frame, index = np.indices((60, 73)).reshape(2, -1)
    ids = index*1057+39
    delay = rng.uniform(-.003, .003, len(ids))
    left = rng.uniform([-width, -width, .45], [width, width, 2.5], size=(len(ids), 3))
    rate = np.column_stack([np.interp(d["t"], d["raw_t"], a) for a in d["gyro"].T])
    inverse = Rotation.from_rotvec(-delay[:, None]*(rate[frame] @ rig[0, :3, :3]))
    lever = rig[0, :3, :3].T @ rig[0, :3, 3]
    right = (inverse.apply(left+lever)-lever-rig[1, :3, 3]) @ rig[1, :3, :3]
    left /= np.linalg.norm(left, axis=1)[:, None]
    right /= np.linalg.norm(right, axis=1)[:, None]
    d["obs0"] = rng.permutation(np.c_[frame, ids, delay*0., left])
    d["obs1"] = rng.permutation(np.c_[frame, ids, delay, right])
    return d, rig


def evidence():
    old = dict(median_mrad=30., p90_mrad=42., bias_log=.05, abs_log=.12)
    new = dict(median_mrad=4., p90_mrad=9., bias_log=.03, abs_log=.09)
    profiles = {"current": old, KEY: new}
    paired = dict(angle_wins=70, depth_wins=50, bias_influence=.02,
                  current=dict(old, p90_abs_log=.38))
    paired[KEY] = dict(new, p90_abs_log=.21)
    holdout = {"scale_sigma": .025, "1": dict(count=400, points=80, frames=58,
                                               profiles=profiles, tracks=paired)}
    direct = dict(count=500, points=100, frames=56, improved=82,
                  current=dict(median_deg=1.5, p90_deg=2.5),
                  candidate=dict(median_deg=.1, p90_deg=.35))
    return direct, holdout


class TrialFiles(unittest.TestCase):
    def test_perturb_in_local_frame_only(self):
        base = fixtures.fixture()
        base["sensors"]["camera"][1]["calibration"]["Ext"]["Rotation"] = np.roll(
            Rotation.from_matrix(rotate([4., 12., -1.])).as_quat(), 1).tolist()
        saved = deepcopy(base)
        before = np.array(rig_rotation_trial.reference(base, "left-hand")["reference"])
        for camera in (1, 2):
            trial = rig_rotation_trial.inject(base, "left-hand", camera, [0., -3., 0.], 2.)
            rig = np.array(rig_rotation_trial.reference(trial, "left-hand")["reference"])
            expected = before.copy()
            expected[camera, :3, :3] = before[camera, :3, :3] @ rotate([0., -2., 0.])
            np.testing.assert_allclose(rig, expected, atol=1.e-12, rtol=0.)
            self.assertEqual(base, saved)
        for axis in ([0., 0., 0.], [0., np.nan, 1.], [.4]):
            with self.assertRaises(ValueError):
                rig_rotation_trial.inject(base, "left-hand", 1, axis, .5)

    def test_existing_calibration_is_never_overwritten(self):
        import contextlib
        import io
        import yaml
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"input.yaml"
            path.write_text(yaml.safe_dump(fixtures.fixture()))
            prior = path.read_bytes()
            args = ["trial", "--calib-yaml", str(path), "--pair", "left-hand",
                    "--angle-deg", "2", "--out", str(path)]
            with patch.object(sys, "argv", args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    rig_rotation_trial.main()
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(prior, path.read_bytes())


class StereoSeed(unittest.TestCase):
    def test_cold_start_and_row_compensation(self):
        d, truth = known_tracks()
        wrong = truth.copy()
        wrong[1, :3, :3] = np.nan
        result, report = stereo.estimate(stereo.pairs(d, wrong))
        np.testing.assert_allclose(result, truth[1, :3, :3], atol=2.e-7, rtol=0.)
        self.assertEqual(report["points"], 73)
        # The optical association is independent of the erroneous prior.
        wrong[1, :3, :3] = truth[1, :3, :3] @ rotate([4., -2., 1.])
        score = stereo.compare(d, wrong, truth)
        self.assertEqual(score["improved"], 73)
        self.assertLess(score["candidate"]["p90_deg"], 1.e-8)
        self.assertGreater(score["current"]["median_deg"], 1.)

    def test_outliers_and_degeneracy(self):
        d, truth = known_tracks()
        d["obs1"][::10, 3:] = [0., 1., 0.]
        r, _ = stereo.estimate(stereo.pairs(d, truth))
        self.assertLess(np.rad2deg(Rotation.from_matrix(r.T @ truth[1, :3, :3]).magnitude()), .02)
        d["obs1"] = d["obs1"][:119]
        with self.assertRaisesRegex(ValueError, "support"):
            stereo.estimate(stereo.pairs(d, truth))
        d, truth = known_tracks()
        n, r, ids, frames, left = stereo.pairs(d, truth)
        with self.assertRaisesRegex(ValueError, "geometry"):
            stereo.estimate((np.tile([0., 1., 0.], (len(n), 1)), r, ids, frames, left))

    def test_narrow_angular_coverage_is_not_evidence_for_all_axes(self):
        d, truth = known_tracks(width=.32)
        with self.assertRaisesRegex(ValueError, "geometry"):
            stereo.estimate(stereo.pairs(d, truth))

    def test_noncommuting_seed_and_fit_use_the_active_frame(self):
        active = np.array(identity()["reference"])
        active[1, :3, :3] = rotate([2., -4., 1.])
        seed = active[1, :3, :3] @ rotate([-2., 3., 1.])
        fit = fitted(active, .4)
        fit["seed"] = seed.tolist()
        sample = stats.measurement(fit, active, {})["values"]
        np.testing.assert_allclose(sample[KEY]["epipolar"], [-2., 3., 1.], atol=1.e-9)
        moved = stats.compose(active, {KEY: sample[KEY]["value"]}, [KEY])
        np.testing.assert_allclose(moved[1, :3, :3], seed @ rotate([.4, 0., 0.]), atol=1.e-10)
        self.assertEqual(set(sample), set(parts.KEYS))

    def test_axis_support_rejects_bias_disagreement_and_scatter(self):
        cfg = stats.rolling_policy(stereo_recovery=True)
        rows = [dict(value=[-2., .27, 1.], epipolar=[-2.1, .38, .41]) for _ in range(20)]
        mask, info = stereo.axes(rows, cfg)
        self.assertEqual(mask.tolist(), [True, False, False])
        self.assertEqual(info["axes"], ["x"])
        for i, row in enumerate(rows):
            row["epipolar"][0] += (-1)**i*.3
        self.assertFalse(stereo.axes(rows, cfg)[0].any())

    def test_opt_in_and_checkpoint_policy(self):
        parser = argparse.ArgumentParser()
        rig_options.add_options(parser)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"rig.json"
            self.assertNotIn("stereo_recovery", rig_options.resolve(parser.parse_args([]), path))
            for extra in [["--update-components", "rotation"], ["--update-components", "2.length"],
                          ["--online-method", "batch"], ["--fit-windows", "11"], ["--wins", "2"],
                          ["--baseline-test", "metric"]]:
                with self.assertRaises(ValueError):
                    rig_options.resolve(parser.parse_args(["--stereo-recovery", *extra]), path)
            args = parser.parse_args(["--stereo-recovery", "--update-components", "none"])
            self.assertTrue(rig_options.requested(args))
            stats.check_policy(stats.rolling_policy(stereo_recovery=True, min_rotation_deg=1.5))
            with self.assertRaises(ValueError):
                stats.rolling_policy(min_rotation_deg=1.5)
            with self.assertRaises(ValueError):
                stats.rolling_policy(stereo_recovery=True, min_rotation_deg=6.1)
            config = rig_options.resolve(args, path)
            self.assertEqual(config["validation"], "stereo_primary")
            online.atomic_save(path, online.initial_state(identity(), -12., 19.02, config))
            self.assertEqual(rig_options.resolve(parser.parse_args([]), path), config)
            with self.assertRaises(ValueError):
                rig_options.resolve(parser.parse_args(["--update-components", KEY]), path)
            online.atomic_save(path, online.initial_state(identity(), -12., 19.02, stats.rolling_policy()))
            with self.assertRaises(ValueError):
                rig_options.resolve(parser.parse_args(["--stereo-recovery"]), path)


class Validation(unittest.TestCase):
    def setUp(self):
        self.cfg = stats.rolling_policy(stereo_recovery=True)
        self.active = np.array(identity()["reference"])
        self.centre = {KEY: [2., -.8, 0.]}
        self.summary = {KEY: dict(ready=True, centre=self.centre[KEY])}
        self.direct, self.holdout = evidence()
        self.sample = dict(value=[2., -.8, .3], epipolar=[2.1, -.9, .2])

    def assess(self):
        row = dict(sample=dict(values={KEY: self.sample}), epipolar=self.direct, holdout=self.holdout)
        return stereo.assess(self.centre, row, self.summary, self.cfg, self.active)[KEY]

    def test_each_axis_needs_fresh_support(self):
        self.assertIsNone(self.assess()["reason"])
        for name in ("epipolar", "value"):
            prior = self.sample[name]
            self.sample[name] = [2., -.2, 0.]
            self.assertEqual(self.assess()["reason"], "unsupported_axis")
            self.sample[name] = prior

    def test_metric_and_epipolar_scores_cannot_replace_each_other(self):
        self.direct["improved"] = 59
        self.assertEqual(self.assess()["reason"], "epipolar_regression")
        self.direct["improved"] = 90
        self.holdout["1"]["tracks"]["angle_wins"] = 47
        self.assertEqual(self.assess()["reason"], "weak_track_gain")
        self.holdout["scale_sigma"] = .051
        self.assertEqual(self.assess()["reason"], "weak_primary_scale")
        self.holdout = dict(failure="no map")
        self.assertEqual(self.assess()["reason"], "missing_primary_map")
        self.direct["current"]["median_deg"] = np.nan
        with self.assertRaises(ValueError):
            self.assess()

    def test_signed_depth_uncertainty_is_bounded_and_requires_paired_depth_wins(self):
        edge = self.holdout["1"]
        new = edge["profiles"][KEY]
        new["bias_log"] = .081
        self.assertIsNone(self.assess()["reason"])
        self.assertLessEqual(self.assess()["bias_tolerance"], .025*np.sqrt(2.))
        for d, k, v in [(edge["tracks"], "depth_wins", 40),
                        (new, "abs_log", .121),
                        (edge["tracks"][KEY], "p90_abs_log", .39)]:
            prev = d[k]
            d[k] = v
            self.assertEqual(self.assess()["reason"], "holdout_depth_regression")
            d[k] = prev
        new["bias_log"] = .089
        edge["tracks"]["bias_influence"] = .5
        self.assertEqual(self.assess()["reason"], "holdout_depth_regression")


class Publication(unittest.TestCase):
    def setUp(self):
        self.good = True
        self.seed = [3.8, -.26, -.018]

    def solve(self, data, active, noise, trials):
        row = fitted(active, .1, direction=0., length=0.)
        row["seed"] = (active[1, :3, :3] @ rotate(self.seed)).tolist()
        if trials:
            direct, holdout = evidence()
            if not self.good:
                holdout.update(scale_sigma=.15)
            row.update(epipolar_check=direct, holdout=holdout)
        return row

    def process(self, engine, index):
        with patch.object(stereo, "solve", self.solve):
            return engine.process(tracks(index))

    def test_publication_monitor_and_replay(self):
        for mode in (KEY, "none"):
            cfg = stats.rolling_policy(mode, stereo_recovery=True)
            e = online.OnlineRig(identity(), -12., config=cfg)
            for i in range(14):
                r = self.process(e, i)
                self.assertEqual(e.snapshot()[0], 0)
            self.assertEqual(r["streak"][KEY], 2)
            candidate = r["candidate"]
            self.assertEqual(candidate[KEY][1:], [0., 0.])
            self.assertEqual(r["statistics"][KEY]["axes"], ["x"])
            online.verify(e.state, identity(), -12., 19.02, cfg)
            result = self.process(e, 14)
            v, moved = e.snapshot()
            if mode == "none":
                self.assertEqual(result["action"], "monitor_pass")
                np.testing.assert_array_equal(moved, identity()["reference"])
                self.assertEqual(v, 0)
                info = rig_status.describe(e.state)["recovery"]
                self.assertEqual(info["monitor_passes"], 1)
                self.assertNotIn("published", info)
                continue
            self.assertEqual(result["action"], "update")
            self.assertEqual(v, 1)
            self.assertEqual(result["candidate"], candidate)
            base = np.array(identity()["reference"])
            np.testing.assert_array_equal(base[:, :, 3], moved[:, :, 3])
            np.testing.assert_array_equal(base[[0, 2]], moved[[0, 2]])
            online.verify(e.state, identity(), -12., 19.02, cfg)
            report = rig_status.describe(e.state)
            self.assertEqual(report["last_publication"], candidate)
            info = report["recovery"]
            self.assertEqual(info["axis_floor_deg"], .35)
            self.assertEqual(info["track_gain_pct"], 15.)
            accepted = info["published"]
            self.assertEqual(accepted["validation"], "consecutive")
            self.assertEqual(accepted["windows"], 3)
            self.assertAlmostEqual(accepted["min_epipolar_gain_pct"], 100.*(1.-.1/1.5))
            self.assertAlmostEqual(accepted["min_metric_gain_pct"], 100.*(1.-4./30.))
            self.assertEqual(accepted["depth_allowances"], 0)
            for key in ("axes", "metric", "direct", "clock"):
                altered = deepcopy(e.state)
                proof = altered["updates"][0]
                final = proof["checks"][-1]
                if key == "axes":
                    proof["centres"][KEY][1] = .2
                elif key == "metric":
                    final["holdout"]["1"]["tracks"]["angle_wins"] = 10
                elif key == "direct":
                    final["epipolar"]["improved"] = 0
                else:
                    final["start_ns"] = proof["checks"][0]["end_ns"]
                with self.assertRaises(ValueError):
                    online.verify(altered, identity(), -12., 19.02, cfg)

    def test_transient_offset_does_not_publish_and_a_new_plateau_only_publishes_once(self):
        cfg = stats.rolling_policy(stereo_recovery=True)
        e = online.OnlineRig(identity(), -12., config=cfg)
        changes = []
        # Simulate one short disturbance, a return to normal, then a new stable mount.
        for i in range(104):
            shifted = 24 <= i < 30 or i >= 56
            self.seed = [2.8 if shifted and not changes else 0., 0., 0.]
            result = self.process(e, i)
            if result["action"] == "update":
                changes.append(i)
            if i < 56+cfg["fit_windows"]+cfg["wins"]-1:
                self.assertEqual(e.snapshot()[0], 0)
        self.assertEqual(len(changes), 1)
        self.assertLess(changes[0], 56+cfg["history_windows"]+cfg["wins"])
        self.assertEqual(e.snapshot()[0], 1)
        online.verify(e.state, identity(), -12., 19.02, cfg)

    def test_recovery_pause_requires_strength_in_both_scores(self):
        cfg = stats.rolling_policy(stereo_recovery=True, allow_motion_pause=True)
        for weak in (False, True):
            e = online.OnlineRig(identity(), -12., config=cfg)
            def scored(data, active, noise, trials):
                row = self.solve(data, active, noise, trials)
                if weak and trials:
                    # 20% direct improvement passes a normal check, not the pause rule.
                    row["epipolar_check"]["current"]["median_deg"] = .125
                return row
            with patch.object(stereo, "solve", scored):
                for i in range(17):
                    w = tracks(i)
                    if i == 14:
                        w["gyro"] *= 0.
                    result = e.process(w)
            status = rig_status.describe(e.state)
            self.assertEqual(result["streak"][KEY], 2)
            if weak:
                self.assertEqual(status["version"], 0)
                self.assertNotIn("published", status["recovery"])
            else:
                self.assertEqual(status["version"], 1)
                evidence = status["recovery"]["published"]
                self.assertEqual(evidence["windows"], 4)
                self.assertEqual(evidence["validation"], "motion_pause")

    def test_scope_and_cumulative_bound(self):
        cfg = stats.rolling_policy(stereo_recovery=True)
        for magnitude, reason in ((6.4, "large_step"), (3.8, "cumulative_limit"), (.15, "no_supported_axis")):
            e = online.OnlineRig(identity(), -12., config=cfg)
            self.seed = [magnitude, 0., 0.]
            count = 32 if magnitude == 3.8 else 17
            for i in range(count):
                r = self.process(e, i)
            self.assertIn(reason, r["statistics"][KEY]["reasons"])
            self.assertEqual(e.snapshot()[0], int(magnitude == 3.8))

    def test_a_partial_streak_can_finish_but_cannot_restart_after_expiry(self):
        for ending in ("pass", "lose", "gap"):
            cfg = stats.rolling_policy(stereo_recovery=True)
            e = online.OnlineRig(identity(), -12., config=cfg)
            for i in range(21):
                self.good = i >= 19
                r = self.process(e, i)
            self.assertEqual(r["streak"][KEY], 2)
            self.assertEqual(len(e.state["pending"]["checks"]), 9)
            online.verify(e.state, identity(), -12., 19.02, cfg)
            self.good = ending != "lose"
            r = self.process(e, 22 if ending == "gap" else 21)
            if ending == "pass":
                self.assertEqual(r["action"], "update")
            else:
                self.assertTrue(r["expired"])
                self.assertEqual(e.snapshot()[0], 0)
                self.assertFalse((e.state["pending"] or {}).get("checks"))
            online.verify(e.state, identity(), -12., 19.02, cfg)


@unittest.skipUnless(fixtures.ROOT, "Optional Calib Sentinel numerical integration")
class NumericalIntegration(unittest.TestCase):
    def test_large_oblique_rotation_without_an_operational_stereo_odometer(self):
        cfg = stats.rolling_policy(stereo_recovery=True)
        for i in range(18):
            data = block(i)
            (_, observations, _), truth = fixtures.RigNumerics.problem(333+i, 2.2, data)
            if not i:
                wrong = truth.copy()
                wrong[1, :3, :3] = truth[1, :3, :3] @ rotate([3.8, -1.6, 1.8])
                model = dict(identity(), reference=wrong.tolist(),
                             noise=dict(GyroscopeNoiseDensity=.001, AccelerometerNoiseDensity=.03))
                engine = online.OnlineRig(model, -12., config=cfg)
            for k, obs in enumerate(observations):
                data[f"obs{k}"] = np.c_[obs.frame, obs.point, obs.dt, obs.bearing]
            event = engine.process(data)
            if event["action"] == "update":
                break
        v, result = engine.snapshot()
        self.assertEqual(v, 1, event)
        self.assertEqual(event["selected"], [KEY])
        self.assertEqual(event["statistics"][KEY]["axes"], ["x", "y", "z"])
        self.assertLess(parts.distance(truth[1], result[1], "rotation"), .015)
        np.testing.assert_array_equal(result[:, :, 3], wrong[:, :, 3])
        np.testing.assert_array_equal(result[[0, 2]], wrong[[0, 2]])
        online.verify(engine.state, model, -12., 19.02, cfg)


if __name__ == "__main__":
    unittest.main()
