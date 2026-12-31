"""Run with CALIB_SENTINEL_ROOT pointing to the optional solver for numerical tests."""
from copy import deepcopy
from unittest.mock import patch
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rig_calibration as rc
import prepare_worldcode as wc

ROOT = os.environ.get("CALIB_SENTINEL_ROOT")
if ROOT:
    sys.path.insert(0, ROOT)
    import rig_window as rw


def fixture():
    pair = "left-hand"
    names = [*wc.PAIRS[pair], wc.UPPER[pair]]
    def sensor(name, xyz):
        pose = dict(Rotation=[1., 0., 0., 0.], Translation=xyz)
        model = dict(ParentName=names[0], ImageSize=[1920, 1536], IntMat=[1.]*9,
                     DistCoeff=[0.]*4, Noise={}, Ext=pose)
        return dict(name=name, calibration=model)
    cams = [sensor(name, xyz) for name, xyz in zip(names, ([0., 0., 0.], [.047, 0., 0.], [0., .033, 0.]))]
    imu = sensor(wc.IMUS[pair][1], [.03, 0., 0.])
    return dict(alias="wrist", calibrate_date="2026-10-28", sensors=dict(camera=cams, imu=[imu]))


def votes(win=True):
    ref = np.array(rc.reference(fixture(), "left-hand")["reference"])
    values = {k: [20., 20., 20., 20., 0.] for k in rc.controls(ref, ref)}
    values["full"] = [16., 16., 16., 16., 0.]
    if not win:
        values["original_length1"] = [15., 15., 15., 15., 0.]
    return [dict(trials=values) for _ in range(3)]


class RigState(unittest.TestCase):
    def test_locked_chart(self):
        ref = np.array(rc.reference(fixture(), "left-hand")["reference"])
        ref[1, :3, 3] = [.043, .004, -.01]
        chart = rc.RigChart(ref, True)
        x = np.linspace(-.003, .005, 17)
        p = chart.jacobian(x)
        eps = 1.e-7
        finite = [(chart.lift(x+e)-chart.lift(x-e))/(2*eps) for e in eps*np.eye(17)]
        np.testing.assert_allclose(p, np.array(finite).T, atol=1.e-9, rtol=0.)
        v = rc.change(ref, chart.lift(x))[1, :3, 3]
        np.testing.assert_allclose(v @ p[9:12], 0., atol=1.e-15)
        self.assertAlmostEqual(np.linalg.norm(v), chart.length, places=14)
        self.assertGreater(np.linalg.norm(v-chart.t), .0001)
        self.assertEqual(np.linalg.matrix_rank(p), 17)
        ref[1, :3, 3] = 0.
        with self.assertRaises(ValueError):
            rc.RigChart(ref, True)

    def test_primary_lock_and_edge_gate(self):
        ref = np.array(rc.reference(fixture(), "left-hand")["reference"])
        for length_lock in (False, True):
            chart = rc.RigChart(ref, length_lock, True)
            n = 11 if length_lock else 12
            x = np.linspace(-.003, .005, n)
            np.testing.assert_array_equal(chart.lift(x)[:6], 0.)
            p = chart.jacobian(x)
            self.assertEqual(p.shape, (18, n))
            eps = 1.e-7
            fd = [(chart.lift(x+e)-chart.lift(x-e))/(2*eps) for e in eps*np.eye(n)]
            np.testing.assert_allclose(p, np.array(fd).T, atol=1.e-9, rtol=0.)
            moved = rc.change(ref, chart.lift(x))
            self.assertNotIn("original_edge0", rc.controls(ref, moved, length_lock, True))
            moved[0, 0, 3] += .0001
            with self.assertRaises(ValueError):
                rc.controls(ref, moved, length_lock, True)
        rows = votes()
        rows[0]["trials"]["original_edge2"] = [16.2]*4 + [0.]
        self.assertTrue(rc.compare(rows)["passed"])
        self.assertEqual(rc.compare(rows, min_edge_gain_pct=5.)["reasons"], ["original_edge2"])

    def test_calibration_policy(self):
        identity = rc.reference(fixture(), "left-hand")
        meta = rc.metadata("worldcode_wrist_1", identity, -12.25, 19.02, lock_main_baseline=True)
        state = rc.update(None, meta, [dict(start_ns=1, end_ns=3, failure="no motion")])
        next_meta = dict(meta, worldcode="worldcode_wrist_2")
        rc.check_next(state, next_meta, 4)
        with self.assertRaises(ValueError):
            rc.check_next(state, dict(next_meta, lock_main_baseline=False), 4)
        with self.assertRaises(ValueError):
            rc.calibration_policy(True, 5.)
        with self.assertRaises(ValueError):
            rc.calibration_policy(False, np.nan)
        with self.assertRaises(ValueError):
            rc.combine([dict(info=np.eye(17), rhs=np.zeros(17))])
        r = np.array(identity["reference"])
        self.assertNotIn("original_length1", rc.controls(r, r, True))
        with self.assertRaises(ValueError):
            rc.controls(r, rc.change(r, .001*np.ones(18)), True)

    def test_length_gain_must_be_independent_and_pooled(self):
        rows = votes()
        self.assertTrue(rc.compare(rows, 5.)["passed"])
        rows[0]["trials"]["original_length1"] = [16.2]*4 + [0.]
        self.assertTrue(rc.compare(rows)["passed"])
        self.assertEqual(rc.compare(rows, 5.)["reasons"], ["original_length1"])
        # Two windows win but the pooled cost does not clear the threshold.
        rows = votes()[:2] + [dict(trials=dict(votes()[0]["trials"], original_length1=[9.]*4 + [0.]))]
        self.assertEqual(rc.compare(rows, 5.)["votes"]["original_length1"], 2)
        self.assertEqual(rc.compare(rows, 5.)["reasons"], ["original_length1"])

    def test_validation_veto(self):
        self.assertTrue(rc.compare(votes())["passed"])
        self.assertFalse(rc.compare(votes(False))["passed"])
        self.assertFalse(rc.compare(votes()[:1])["passed"])
        self.assertFalse(rc.compare([dict(failure="no motion")])["passed"])
        v = votes()
        v[0]["trials"]["full"][2] = 22.
        self.assertIn("sensor_regression", rc.compare(v)["reasons"])

    def test_length_control(self):
        ref = np.array(rc.reference(fixture(), "left-hand")["reference"])
        test = ref.copy()
        test[1, :3, 3] = [.042, .006, 0.]
        test[1, :3, :3] = Rotation.from_rotvec([0., .01, 0.]).as_matrix()
        controls = rc.controls(ref, test)
        v = controls["original_length1"][1, :3, 3]
        self.assertAlmostEqual(np.linalg.norm(v), .047)
        np.testing.assert_allclose(np.cross(v, test[1, :3, 3]), 0., atol=1.e-15)
        np.testing.assert_array_equal(controls["original_length1"][1, :3, :3], test[1, :3, :3])
        np.testing.assert_array_equal(controls["original_edge1"], ref)

    def test_time_and_equipment(self):
        identity = rc.reference(fixture(), "left-hand")
        state = dict(schema=rc.SCHEMA, through_ns=80, records=[dict(worldcode="worldcode_wrist_1")],
                     checks=[], identity=identity, offset_ms=-12.25, row_us=19.02)
        meta = rc.metadata("worldcode_wrist_2", identity, -12.25, 19.02)
        rc.check_next(state, meta, 81)
        for x in [dict(meta, worldcode="worldcode_wrist_1"), dict(meta, worldcode="worldcode_other_2"),
                  dict(meta, row_us=10.), dict(meta, identity=dict(identity, version="2025"))]:
            with self.assertRaises(ValueError):
                rc.check_next(state, x, 90)
        with self.assertRaises(ValueError):
            rc.check_next(state, meta, 80)
        with self.assertRaises(ValueError):
            rc.update(state, meta, [dict(start_ns=81, end_ns=90), dict(start_ns=88, end_ns=99)])


@unittest.skipUnless(ROOT, "Optional Calib Sentinel numerical integration")
class RigNumerics(unittest.TestCase):
    @staticmethod
    def problem(seed=333, extent=.4, sequence=None):
        # Exact SI acceleration and angular velocity with non-collinear excitation.
        rng = np.random.default_rng(seed)
        if sequence is None:
            t = np.arange(37)*.08
            raw = np.arange(601)*.005
            gyro = np.c_[.9*np.sin(raw*5), .6*np.cos(raw*7), .45*np.sin(raw*8)]
            accel = np.c_[1.9*np.sin(raw*9), 1.8*np.cos(raw*6), 9.8+np.sin(raw*8)]
        else:
            t, raw, gyro, accel = (sequence[k] for k in ("t", "raw_t", "gyro", "accel"))
        imu = rw.ba.Preintegration(t, SimpleNamespace(t=raw, gyro=gyro, accel=accel), .001, .03)
        gravity = np.array([0., 0., -9.8])
        bg, ba = np.zeros(3), np.zeros(3)
        rotations, poses, speeds = [np.eye(3)], [np.zeros(3)], [np.zeros(3)]
        for dt, r, p, v in zip(imu.dt, *imu.integrate(bg, ba)):
            poses.append(poses[-1]+dt*speeds[-1]+rotations[-1]@p+.5*dt*dt*gravity)
            speeds.append(speeds[-1]+rotations[-1]@v+dt*gravity)
            rotations.append(rotations[-1]@r)
        end = np.asarray(poses)
        end -= t[:, None]*end[-1]/t[-1]
        speeds = np.asarray(speeds)
        speeds -= np.asarray(poses)[-1]/t[-1]
        rig = np.array(rc.reference(fixture(), "left-hand")["reference"])
        rig[2, :3, :3] = Rotation.from_euler("x", 88., degrees=True).as_matrix()
        rig[0, :3, :3] = Rotation.from_rotvec([.04, .12, -.03]).as_matrix()
        xyz = rng.uniform([-extent, -extent, .7], [extent, extent, 2.], size=(45, 3))
        pts = np.vstack((xyz, xyz @ rig[2, :3, :3].T))
        s = rw.ba.State(np.array(rotations), end, speeds, pts, rig[0, :3, :3], rig[0, :3, 3],
                        np.eye(3), np.zeros(3), bg, ba, gravity)
        f = np.repeat(np.arange(len(t)), len(xyz))
        gyro0 = np.column_stack([np.interp(t, raw, v) for v in gyro.T])
        observations = []
        for k in range(3):
            ids = np.arange(len(f)) % len(xyz) + (len(xyz) if k==2 else 0)
            dt = rng.uniform(-.012, .012, size=len(f))
            obs = rw.ba.Sightings(f, ids, np.full(len(f), k!=0), None, dt, np.zeros(len(f)), gyro0)
            p = obs.camera_points(s)[0]
            if k:
                p = (p-rig[k, :3, 3])@rig[k, :3, :3]
            obs.bearing = rw.ba.unit(p)
            observations.append(obs)
        return (s, observations, imu), rig

    def test_geometry_gradients_and_recovery(self):
        initial, truth = self.problem()
        state, obs, imu = initial
        delta = np.deg2rad(np.array([.09, -.12, .08, -.10, .08, -.04]*3))
        start = rw.change(truth, delta)
        def system(r):
            return rw.system(state, r, obs, imu)
        costs, jac, error = system(start)
        self.assertGreater(costs.sum(), 1.)
        grad = 2*(jac.T@error)[:18]
        eps = 1.e-7
        finite = [(system(rw.change(start, e))[0].sum()-system(rw.change(start, -e))[0].sum())/(2*eps)
                  for e in np.eye(18)*eps]
        np.testing.assert_allclose(grad, finite, rtol=2.e-5, atol=1.e-3)
        fitted = rw.optimize(initial, start)
        h, b = np.array(fitted["info"]), np.array(fitted["rhs"])
        result = rw.change(start, np.linalg.solve(h, b))
        err = rw.difference(truth, result).reshape(3, 6)
        self.assertLess(np.max(np.abs(np.rad2deg(err[:, :3]))), .01)
        self.assertLess(np.max(np.abs(err[:, 3:])), .0004)

    def test_locked_recovery_and_intermediate_steps(self):
        initial, truth = self.problem()
        chart = rc.RigChart(truth, True)
        delta = np.deg2rad(np.array([.09, -.12, .08, -.10, .08, -.04]*3))
        start = rw.change(truth, chart.lift(np.delete(delta, 11)))
        length = chart.length
        original = rw.system
        def observe(state, rig, obs, imu):
            self.assertAlmostEqual(np.linalg.norm(rig[1, :3, 3]), length, places=14)
            return original(state, rig, obs, imu)
        with patch.object(rw, "system", side_effect=observe) as monitored:
            fitted = rw.optimize(initial, start, lock_main_baseline=True)
        self.assertGreater(monitored.call_count, 2)
        h, b = np.array(fitted["info"]), np.array(fitted["rhs"])
        self.assertEqual(h.shape, (17, 17))
        result = rw.change(start, rc.RigChart(start, True).lift(np.linalg.solve(h, b)))
        err = rw.difference(truth, result).reshape(3, 6)
        self.assertLess(np.max(np.abs(np.rad2deg(err[:, :3]))), .01)
        self.assertLess(np.max(np.abs(err[:, 3:])), .0004)
        self.assertAlmostEqual(np.linalg.norm(result[1, :3, 3]), length, places=14)

    def test_locked_primary_solver(self):
        initial, truth = self.problem()
        for lock in (False, True):
            chart = rc.RigChart(truth, lock, True)
            dx = np.linspace(-.001, .001, len(chart.prior))
            start = rw.change(truth, chart.lift(dx))
            result = rw.optimize(initial, start, lock_main_baseline=lock, lock_primary=True)
            np.testing.assert_array_equal(result["delta"][:6], 0.)
            self.assertEqual(len(result["rhs"]), len(dx))
            combined = rc.RigChart(start, lock, True).lift(np.linalg.solve(result["info"], result["rhs"]))
            error = rw.difference(truth, rw.change(start, combined)).reshape(3, 6)
            self.assertLess(np.max(abs(np.rad2deg(error[:, :3]))), .01)
            self.assertLess(np.max(abs(error[:, 3:])), .0004)

    def test_full_history_and_working_copy(self):
        for policy in [{}, dict(lock_main_baseline=True), dict(min_baseline_gain_pct=5.),
                       dict(lock_primary=True), dict(lock_primary=True, lock_main_baseline=True,
                                                    min_edge_gain_pct=5.)]:
            with self.subTest(policy=policy):
                self.history(policy)

    def history(self, policy):
        cal = fixture()
        identity = rc.reference(cal,"left-hand")
        prior = np.array(identity["reference"])
        old = deepcopy(cal)
        state = None
        info = 1.e8*np.eye(18)
        delta = np.array([.001, .002, -.003, .001, -.002, .001]*3)
        locked = policy.get("lock_main_baseline")
        if locked:
            info = 1.e8*np.eye(17)
            delta = np.delete(delta, 11)
        if policy.get("lock_primary"):
            info = info[6:, 6:]
            delta = delta[6:]
        for i in range(14):
            meta = rc.metadata("worldcode_wrist_"+str(i), identity, -12.25, 19.02, **policy)
            rows = votes() if i>=12 else [dict(motion_m=.12, accel_bias=[0.]*3, gyro_bias=[0.]*3,
                                              info=info.tolist(),rhs=(info@delta).tolist()) for _ in range(3)]
            if i >= 12 and locked:
                for row in rows:
                    row["trials"].pop("original_length1", None)
            if i >= 12 and policy.get("lock_primary"):
                for row in rows:
                    row["trials"].pop("original_edge0", None)
            for j,r in enumerate(rows):
                r.update(start_ns=100*i+10*j,end_ns=100*i+10*j+8)
            state = rc.update(state,meta,rows,rc.validation_due(state))
            self.assertEqual(state["validated"], i==13)
            if i<13:
                self.assertIsNone(rc.for_session(state,cal,"left-hand","worldcode_wrist_later",1600,19.02))
        copy = rc.for_session(state,cal,"left-hand","worldcode_wrist_later",1600,19.02)
        self.assertEqual(cal,old)
        got = np.array(rc.reference(copy,"left-hand")["reference"])
        if locked:
            self.assertAlmostEqual(np.linalg.norm(got[1, :3, 3]), np.linalg.norm(prior[1, :3, 3]), places=14)
            self.assertGreater(np.linalg.norm(got[1, :3, 3] - prior[1, :3, 3]), .001)
        if policy.get("lock_primary"):
            self.assertEqual(copy["sensors"]["imu"], old["sensors"]["imu"])
            np.testing.assert_array_equal(got[0], prior[0])
        if policy.get("min_edge_gain_pct"):
            wrong = dict(state, min_edge_gain_pct=1.)
            with self.assertRaises(ValueError):
                rc.for_session(wrong,cal,"left-hand","worldcode_wrist_later",1600,19.02)
        self.assertGreater(np.linalg.norm(got-prior), .001)
        np.testing.assert_allclose(got,state["estimate"]["transforms"],atol=1.e-13,rtol=0.)
        state["estimate"]["transforms"][1][0][3] += .01
        with self.assertRaises(ValueError):
            rc.for_session(state,cal,"left-hand","worldcode_wrist_later",1600,19.02)


if __name__ == "__main__":
    unittest.main()
