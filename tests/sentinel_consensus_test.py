"""No external calibration service, ROS bags or WorldCode data needed."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import sentinel_consensus as sc


def wxyz(delta):
    return np.roll(Rotation.from_rotvec(np.deg2rad(delta)).as_quat(), 1).tolist()


REF = dict(rotation_wxyz=wxyz([1., 0., 0.]), translation_m=[.047, 0., 0.])
CAMERAS = ["camera-rtsp-ll-hand", "camera-rtsp-lr-hand"]
RIG = dict(alias="ISuit-V3-01234567", calibrate_date="2026-07-20",
           sensors=dict(camera=[dict(name=CAMERAS[1], calibration=dict(
               ParentName=CAMERAS[0], Ext=dict(Rotation=REF["rotation_wxyz"],
                                             Translation=REF["translation_m"])))]))
CODE = "worldcode_ISuit-V3-01234567_"


class Consensus(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def sample(self, i, offset=.22, valid=True, start=None, prepared=False):
        folder = self.root / str(i)
        folder.mkdir(exist_ok=True)
        device = dict(device=RIG["alias"], group="left", cameras=CAMERAS, worldcode=CODE + str(i))
        sc.atomic_save(folder / "device.json", device)
        start = 100 * i if start is None else start
        windows = {k: dict(source_window_ns=[start + j * 20, start + j * 20 + 19])
                   for j, k in enumerate(("fit", "holdout-01", "holdout-02", "holdout-03"))}
        q = wxyz([1 + offset, 0., 0.])
        if i % 2:
            q = [-a for a in q]
        sel = dict(frame="right_to_left", action="ROTATION_ONLY" if valid else "TRANSLATION_ONLY",
                   update_rotation=valid, updates=dict(Rotation=q) if valid else {},
                   pose=dict(right_to_left=dict(rotation_wxyz=q)))
        report = dict(**device, calibration_version=RIG["calibrate_date"],
                      reference=dict(right_to_left=REF), selection=sel, schema_version=2,
                      camera_method="direct", status="PREPARED" if prepared else "CANDIDATE",
                      input_qc=dict(windows=windows),
                      confidence=dict(rotation=dict(eligible=True, counts=dict(ONLINE=2))))
        path = folder / "result.json"
        sc.atomic_save(path, report)
        return path

    def train(self):
        state = None
        for i in range(12):
            state = sc.advance(state, self.sample(i, 1.4 if i == 4 else .22, i != 7))
        return state

    def test_robust_mean(self):
        st = self.train()
        mean = st["estimate"]
        self.assertEqual((mean["samples"], mean["inliers"]), (11, 10))
        self.assertEqual(mean["rejected"], [CODE + "4"])
        self.assertTrue(mean["stable"] and sc.validation_due(st))
        np.testing.assert_allclose(mean["delta_local_deg"], [.22, 0., 0.], atol=1.e-9)
        self.assertEqual(sc.for_session(st, RIG, CAMERAS, CODE + "new", 1700), None)
        self.assertFalse(sc.estimate(st["samples"][:3], REF)["stable"])
        self.assertFalse(sc.estimate([], REF)["stable"])
        with self.assertRaises(ValueError):
            sc.rotation([0, 0, 0, float("nan")])

    def test_three_axis_noise(self):
        # A fixed sample of independent synthetic observations with alternating signs.
        rng = np.random.default_rng(613)
        target = sc.rotation(REF["rotation_wxyz"]) * Rotation.from_rotvec(np.deg2rad([-.24, .12, .05]))
        errors = rng.normal(scale=.025, size=(20, 3))
        obs = target * Rotation.from_rotvec(np.deg2rad(errors))
        records = [dict(worldcode=CODE + str(i), rotation_wxyz=((-1)**i * np.roll(r.as_quat(), 1)).tolist())
                   for i, r in enumerate(obs)]
        est = sc.estimate(records, REF)
        self.assertTrue(est["stable"])
        retained = [r["worldcode"] not in est["rejected"] for r in records]
        self.assertGreaterEqual(est["inliers"], 18)
        self.assertEqual(est["inliers"], sum(retained))
        recovered = sc.rotation(est["rotation_wxyz"])
        self.assertLess(np.rad2deg((target.inv() * recovered).magnitude()), .02)
        np.testing.assert_allclose(est["cov_deg2"], np.cov(errors[retained], rowvar=False), atol=1.e-6)
        self.assertAlmostEqual(est["nominal_se_deg"], est["scatter_deg"] / np.sqrt(est["inliers"]))

    @mock.patch.object(sc, "check_mean")
    @mock.patch("builtins.print")
    def test_stream_resume_and_reject_duplicate(self, log, check):
        check.return_value = dict(passed=True, votes=dict(ONLINE=3))
        state = self.root / "state.json"
        sources = [self.sample(i, prepared=i >= 12) for i in range(14)]
        sc.stream(state, sources[:11], None, None, None, None)
        self.assertFalse(sc.validation_due(sc.read(state)))
        sc.stream(state, sources[11:], None, None, None, None)
        result = sc.read(state)
        self.assertTrue(result["geometry_validated"])
        self.assertEqual(check.call_count, 2)
        self.assertEqual(len(result["samples"]), 12)
        with self.assertRaises(ValueError):
            sc.stream(state, sources[-1:], None, None, None, None)
        self.assertEqual(sc.read(state), result)

    def test_drift_and_too_large(self):
        samples = [dict(worldcode=CODE + str(i), rotation_wxyz=wxyz([1. + (i >= 5) * .22, 0, 0]))
                   for i in range(10)]
        self.assertIn("inconsistent_halves", sc.estimate(samples, REF)["reasons"])
        for x in samples:
            x["rotation_wxyz"] = wxyz([3., 0., 0.])
        self.assertIn("large_correction", sc.estimate(samples, REF)["reasons"])

    def test_block_repeated_or_foreign_data(self):
        st = sc.advance(None, self.sample(1))
        for f in (self.sample(1, start=200), self.sample(2, start=150), self.sample(0)):
            with self.assertRaises(ValueError):
                sc.advance(st, f)
        f = self.sample(3)
        sc.atomic_save(f, dict(sc.read(f), calibration_version="other"))
        with self.assertRaises(ValueError):
            sc.advance(st, f)
        f = self.sample(4)
        data = sc.read(f)
        data["input_qc"]["windows"]["holdout-01"]["source_window_ns"] = [403, 423]
        sc.atomic_save(f, data)
        with self.assertRaises(ValueError):
            sc.advance(st, f)

    @mock.patch.object(sc, "check_mean")
    def test_check_on_new_sessions_only(self, check):
        check.return_value = dict(passed=True, votes=dict(ONLINE=2))
        st = self.train()
        with self.assertRaises(ValueError):
            sc.advance(st, self.sample(12, prepared=True))
        st = sc.advance(st, self.sample(12, offset=-1., prepared=True), validate=True)
        self.assertFalse(st["geometry_validated"])
        st = sc.advance(st, self.sample(13, offset=-1., prepared=True), validate=True)
        self.assertTrue(st["geometry_validated"] and sc.validation_due(st))
        self.assertEqual(len(st["samples"]), 12)
        self.assertAlmostEqual(sc.for_session(st, RIG, CAMERAS, CODE + "new", 1500)[1],
                               wxyz([1.22, 0., 0.])[1])
        for rig, cams, code, time in [(RIG, CAMERAS, CODE + "new", 1000),
                                      (RIG, CAMERAS, CODE + "2", 1500),
                                      (RIG, CAMERAS[::-1], CODE + "new", 1500),
                                      (RIG, CAMERAS, "other", 1500),
                                      (dict(RIG, calibrate_date="other"), CAMERAS, CODE + "new", 1500)]:
            with self.assertRaises(ValueError):
                sc.for_session(st, rig, cams, code, time)
        bad = copy.deepcopy(st)
        bad["validation"][0]["tested_wxyz"] = REF["rotation_wxyz"]
        with self.assertRaises(ValueError):
            sc.for_session(bad, RIG, CAMERAS, CODE + "new", 1500)
        check.return_value = dict(passed=False, votes=dict(ONLINE=0))
        st = sc.advance(st, self.sample(14, prepared=True), validate=True)
        self.assertFalse(st["geometry_validated"] or sc.validation_due(st))
        st = sc.advance(st, self.sample(15))
        self.assertFalse(st["validation"] or st["geometry_validated"])


if __name__ == "__main__":
    unittest.main()
