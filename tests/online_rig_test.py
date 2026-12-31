"""Policy tests independent of the optional solver, plus synthetic VI recovery."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rig_calibration_test as fixtures
import rig_calibration as rc
import online_rig as online
import rig_components as parts
from rig_gates import motion_gate, track_gate


def identity():
    return rc.reference(fixtures.fixture(), "left-hand")


def window(i):
    t = np.arange(37)*.08
    raw = np.arange(579)*.005
    gyro = np.c_[.9*np.sin(raw*5), .6*np.cos(raw*7), .45*np.sin(raw*8)]
    accel = np.c_[1.9*np.sin(raw*9), 1.8*np.cos(raw*6), 9.8+np.sin(raw*8)]
    start = int(3.e9*i)
    data = dict(t=t, raw_t=raw, gyro=gyro, accel=accel, start_ns=start, end_ns=start+2_890_000_000)
    f, ids = np.indices((len(t), 40)).reshape(2, -1)
    xy = np.random.default_rng(i).uniform(-.5, .5, size=(len(f), 2))
    rays = np.c_[xy, np.sqrt(1.-np.sum(xy**2, axis=1))]
    for k in range(3):
        data[f"obs{k}"] = np.c_[f, ids, np.zeros(len(f)), rays]
    return data


def fit(dx=None):
    if dx is None:
        dx = np.zeros(18)
        dx[6] = .004
        dx[9:12] = [.0007, .001, 0.]
        dx[14] = -.003
        dx[15:18] = [0., .0009, .001]
    h = np.eye(18)*1.e10
    return dict(info=h.tolist(), rhs=(h @ dx).tolist(), motion_m=.3, observations=[1500]*3)


def simulated(data, active, noise, trials):
    return dict(**fit(), current=[100.]*5, trials={k: [85.]*5 for k in trials}, failures={})


class Quality(unittest.TestCase):
    def test_sensor_gates(self):
        w = window(1)
        self.assertIsNone(motion_gate(w, {}))
        self.assertIsNone(track_gate(w, {}))
        w["gyro"][:] = 0.
        self.assertEqual(motion_gate(w, {}), "weak_rotation")
        w["gyro"][:, 2] = np.sin(w["raw_t"]*5)
        self.assertEqual(motion_gate(w, {}), "single_axis")
        w = window(1)
        w["accel"][:] = [0., 0., 9.81]
        self.assertEqual(motion_gate(w, {}), "weak_acceleration")
        w["accel"][42, 0] = 50.
        self.assertEqual(motion_gate(w, {}), "excessive_motion")
        w["raw_t"][11:20] += .1
        self.assertEqual(motion_gate(w, {}), "timing_gap")
        w = window(1)
        w["stamps"] = np.tile(np.rint(w["t"]*1.e9).astype("int64")[:, None], (1, 3))
        w["stamps"][:, 1] += 4_000_000
        self.assertEqual(motion_gate(w, {}), "camera_sync")
        w["gyro"][0, 0] = np.nan
        self.assertEqual(motion_gate(w, {}), "invalid_samples")

    def test_reject_before_expensive_work(self):
        engine = online.OnlineRig(identity(), -12., config=parts.policy())
        w = window(0)
        w["gyro"] *= 0.
        with patch.object(online.ro, "tracked") as tracker:
            self.assertEqual(engine.process(w)["reason"], "weak_rotation")
            tracker.assert_not_called()
        with patch.object(online, "solve") as solve:
            w = window(1)
            w["obs1"][:, 1] += 10
            self.assertEqual(engine.process(w)["reason"], "invalid_stereo_ids")
            w = window(2)
            w["obs2"][:, 3:] = [0., 0., 1.]
            self.assertEqual(engine.process(w)["reason"], "weak_tracks2")
            solve.assert_not_called()
        self.assertEqual(len(engine.state["fit"]), 0)

    def test_rank_split_and_drift(self):
        a = np.array(identity()["reference"])
        results = parts.stable_components([fit()]*8, a, a)
        self.assertEqual(len(online.eligible(results, parts.policy("none"))), 6)
        fail = fit()
        fail["info"][0][0] = 0.
        self.assertEqual(parts.stable_components([fail]*8, a, a)["reason"], "rank_deficient")
        bad = fit()
        bad["rhs"][6] *= -1
        m = parts.stable_components([fit()]*4+[bad]*4, a, a)
        self.assertIn("unstable", m["components"]["1.rotation"]["reasons"])
        self.assertFalse(m["components"]["1.direction"]["reasons"])
        a2 = a.copy()
        a2[1, :3, :3] = Rotation.from_rotvec([.016, 0, 0]).as_matrix()
        m = parts.stable_components([fit()]*8, a2, a)
        self.assertIn("large_change", m["components"]["1.rotation"]["reasons"])

    def test_separate_cameras_and_components(self):
        a = np.array(identity()["reference"])
        a[1, :3, 3] = [.043, -.002, .01]
        b = rc.change(a, np.arange(18)*.0002)
        for key in parts.KEYS:
            k = int(key[0])
            new = parts.single(a, b, key)
            np.testing.assert_array_equal(new[[0, 3-k]], a[[0, 3-k]])
            if key.endswith("rotation"):
                np.testing.assert_array_equal(new[k, :3, 3], a[k, :3, 3])
                np.testing.assert_array_equal(new[k, :3, :3], b[k, :3, :3])
            else:
                np.testing.assert_array_equal(new[k, :3, :3], a[k, :3, :3])
                t = new[k, :3, 3]
                src, length = (b, a) if key.endswith("direction") else (a, b)
                self.assertAlmostEqual(np.linalg.norm(t), np.linalg.norm(length[k, :3, 3]), places=14)
                np.testing.assert_allclose(t/np.linalg.norm(t), src[k, :3, 3]/np.linalg.norm(src[k, :3, 3]))

    def test_policy_and_gain(self):
        self.assertEqual(parts.policy("rotation,1.length")["enabled"],
                         ["1.length", "1.rotation", "2.rotation"])
        for kw in (dict(components="0.rotation"), dict(gain_pct=np.nan), dict(wins=1), dict(fit_windows=1)):
            with self.assertRaises(ValueError):
                parts.policy(**kw)
        self.assertEqual(parts.assess([10.]*5, [9.9]*5, 5.)["reason"], "insufficient_gain")
        self.assertEqual(parts.assess([10.]*5, [11., 2., 3., 5., 5.], 5.)["reason"], "sensor_regression")


class Decisions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"wrist.json"
        solver = patch.object(online, "solve", side_effect=simulated)
        self.addCleanup(solver.stop)
        self.solve = solver.start()

    def create(self, mask="1.rotation"):
        return online.OnlineRig(identity(), -12., config=parts.policy(mask), path=self.path)

    def test_rejected_windows_losses_and_gaps_break_streaks(self):
        e = self.create()
        for i in range(10):
            r = e.process(window(i))
        self.assertEqual(r["streak"]["1.rotation"], 2)
        w = window(10)
        w["gyro"] *= 0.
        self.assertEqual(e.process(w)["streak"]["1.rotation"], 0)
        self.assertEqual(e.process(window(11))["streak"]["1.rotation"], 1)
        self.solve.side_effect = lambda *args: dict(simulated(*args), trials={"1.rotation": [99.]*5})
        self.assertEqual(e.process(window(12))["streak"]["1.rotation"], 0)
        self.solve.side_effect = simulated
        e.process(window(13))
        self.assertEqual(e.process(window(17))["streak"]["1.rotation"], 1)
        e.process(window(18))
        self.assertEqual(e.process(window(19))["action"], "update")
        self.assertEqual(self.create().snapshot()[0], 1)

    def test_holdout_and_new_reference(self):
        e = self.create()
        for i in range(10):
            e.process(window(i))
        self.assertTrue(all(not call.args[3] for call in self.solve.call_args_list[:8]))
        self.assertTrue(all(list(call.args[3]) == ["1.rotation"] for call in self.solve.call_args_list[8:]))
        self.assertEqual(len(e.state["fit"]), 8)
        self.assertEqual(e.snapshot()[0], 0)
        e = self.create()
        self.assertEqual(e.process(window(10))["action"], "update")
        version, active = e.snapshot()
        self.assertEqual(version, 1)
        self.assertFalse(e.state["fit"] or e.state["checks"] or e.state["frozen"])
        for i in range(11, 22):
            e.process(window(i))
            np.testing.assert_array_equal(self.solve.call_args.args[1], active)
        self.assertEqual(self.create().snapshot()[0], 2)
        self.assertEqual(e.state["updates"][0]["fit"][-1]["end_ns"], window(7)["end_ns"])
        self.assertEqual(e.state["updates"][1]["fit"][0]["start_ns"], window(11)["start_ns"])

    def test_monitor_only_and_timeout(self):
        e = self.create("none")
        for i in range(11):
            r = e.process(window(i))
        self.assertEqual(r["action"], "monitor_pass")
        np.testing.assert_array_equal(e.snapshot()[1], identity()["reference"])
        for i in range(11, 21):
            e.process(window(i))
        self.assertTrue(e.process(window(60))["expired"])
        self.assertEqual(len(e.state["fit"]), 1)
        self.assertEqual(e.snapshot()[0], 0)

    def test_competing_components_commit_only_best_actual_trial(self):
        def trial(*args):
            r = simulated(*args)
            if r["trials"]:
                r["trials"]["2.direction"] = [65.]*5
            return r
        self.solve.side_effect = trial
        e = self.create("1.length,2.direction")
        for i in range(11):
            r = e.process(window(i))
        self.assertEqual(r["component"], "2.direction")
        a = e.snapshot()[1]
        np.testing.assert_array_equal(a[:2], identity()["reference"][:2])
        self.assertAlmostEqual(np.linalg.norm(a[2, :3, 3]), .033, places=14)
        self.assertGreater(abs(a[2, 2, 3]), .0008)

    def test_overload_breaks_streak_and_failed_round_expires(self):
        e = self.create()
        for i in range(10):
            e.process(window(i))
        interrupted = e.process(dict(window(10), interrupted=True))
        self.assertEqual(interrupted["streak"]["1.rotation"], 1)
        self.solve.side_effect = lambda *args: dict(simulated(*args), trials={})
        for i in range(11, 17):
            r = e.process(window(i))
        self.assertTrue(r["expired"])
        self.assertIsNone(e.state["frozen"])
        self.assertEqual(e.snapshot()[0], 0)
        self.assertEqual(e.process(window(17))["samples"], 1)

    def test_guard_history_and_working_copy(self):
        e = self.create()
        for i in range(11):
            e.process(window(i))
        with self.assertRaises(ValueError):
            e.process(window(10))
        with self.assertRaises(ValueError):
            self.create("length")
        with self.assertRaises(ValueError):
            online.OnlineRig(identity(), -11., path=self.path)
        calib = fixtures.fixture()
        before = deepcopy(calib)
        def apply(state, start=e.state["through_ns"]+1):
            return rc.for_session(state, calib, "left-hand", "worldcode_wrist_next", start, 19.02)
        working = apply(e.state)
        self.assertEqual(before, calib)
        self.assertEqual(working["sensors"]["imu"], calib["sensors"]["imu"])
        np.testing.assert_allclose(rc.reference(working, "left-hand")["reference"], e.snapshot()[1], atol=1.e-12)
        with self.assertRaises(ValueError):
            apply(e.state, e.state["through_ns"])
        for target in ("evidence", "active", "identity", "candidate", "order"):
            damaged = deepcopy(e.state)
            proof = damaged["updates"][0]
            if target == "evidence":
                proof["checks"][1]["trials"]["1.rotation"] = [99.]*5
            elif target == "active":
                damaged["active"][1][0][3] += .0001
            elif target == "identity":
                damaged["identity"]["device"] = "other"
            elif target == "order":
                proof["checks"][0]["start_ns"] = proof["fit"][-1]["end_ns"]
            else:
                proof["frozen"]["transforms"][2][2][3] += .0001
            with self.assertRaises(ValueError):
                apply(damaged)


class LiveInput(unittest.TestCase):
    def test_frame_stream_preserves_timing(self):
        e = online.OnlineRig(identity(), -12., config=parts.policy())
        worker = online.LiveRig(e)
        self.addCleanup(worker.close)
        # Two 30 Hz camera blocks, each with 200 Hz SI IMU coverage.
        timestamps = 1_000_000_000 + np.rint(np.arange(152)*1.e9/30).astype("int64")
        ns = np.arange(970_000_000, timestamps[-1], 5_000_000)
        im = np.zeros((2, 2), np.uint8)
        previous = 0
        results = []
        with patch.object(e, "process", side_effect=lambda block: block):
            for i, stamp in enumerate(timestamps):
                im.fill(i)
                end = np.searchsorted(ns, stamp, side="right")
                batch = ns[previous:end]
                previous = end
                a = np.zeros((len(batch), 3))
                f = worker.push([stamp, stamp+1000, stamp-1000], [im]*3, batch, a, a)
                if f is not None:
                    results.append(f.result())
        self.assertEqual(len(results), 2)
        self.assertLess(results[0]["end_ns"], results[1]["start_ns"])
        for j, data in enumerate(results):
            np.testing.assert_array_equal(data["stamps"][:, 0], timestamps[j*76:j*76+76:2])
            self.assertLess(data["raw_t"][0], 0.)
            self.assertGreater(data["raw_t"][-1], data["t"][-1])
            self.assertEqual(data["images"][2][0][0, 0], j*76)

    def test_nonblocking_overload_discards_evidence(self):
        e = online.OnlineRig(identity(), -12., config=parts.policy())
        worker = online.LiveRig(e)
        self.addCleanup(worker.close)
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        def process(block):
            started.set()
            release.wait(3.)
            return block["interrupted"]
        def submit(i):
            w = window(i)
            stamps = i*3_000_000_000+np.tile(np.rint(w["t"]*1.e9).astype("int64")[:, None], (1, 3))
            imu = i*3_000_000_000-12_000_000+np.rint(w["raw_t"]*1.e9).astype("int64")
            return worker.submit(stamps, (), imu, w["gyro"], w["accel"])
        with patch.object(e, "process", side_effect=process):
            first = submit(0)
            self.assertTrue(started.wait(2.))
            second = submit(1)
            self.assertIsNone(submit(2))
            release.set()
            self.assertFalse(first.result())
            self.assertFalse(second.result())
            self.assertTrue(submit(3).result())
            self.assertEqual(worker.dropped, 1)


@unittest.skipUnless(fixtures.ROOT, "Optional Calib Sentinel numerical integration")
class Recovery(unittest.TestCase):
    def test_independent_vi_windows_recover_components(self):
        for kind in parts.KINDS:
            with self.subTest(kind=kind):
                self.recover(kind)

    def recover(self, kind):
        for i in range(11):
            (_, observations, _), truth = fixtures.RigNumerics.problem(333+i, .65)
            if not i:
                initial = truth.copy()
                if kind == "rotation":
                    initial[1, :3, :3] = truth[1, :3, :3] @ Rotation.from_euler("x", .3, degrees=True).as_matrix()
                elif kind == "direction":
                    initial[1, :3, 3] = Rotation.from_euler("z", .0015/.047).apply(truth[1, :3, 3])
                else:
                    initial[1, :3, 3] *= (.047+.0015)/.047
                model = dict(identity(), reference=initial.tolist(),
                             noise=dict(GyroscopeNoiseDensity=.001, AccelerometerNoiseDensity=.03))
                e = online.OnlineRig(model, -12., config=parts.policy("1."+kind))
            w = window(i)
            for k, obs in enumerate(observations):
                w[f"obs{k}"] = np.c_[obs.frame, obs.point, obs.dt, obs.bearing]
            r = e.process(w)
            self.assertNotEqual(r["action"], "skip", r)
        self.assertEqual(r["action"], "update", r)
        version, active = e.snapshot()
        self.assertEqual(version, 1)
        self.assertLess(parts.distance(truth[1], active[1], kind), .01)
        np.testing.assert_array_equal(active[[0, 2]], initial[[0, 2]])
        for other in set(parts.KINDS)-{kind}:
            self.assertLess(parts.distance(initial[1], active[1], other), 1.e-12)


if __name__ == "__main__":
    unittest.main()
