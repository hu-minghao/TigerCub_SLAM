"""Exercise streaming GNSS CSV ingestion with fixed, independently known positions."""
from pathlib import Path
import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest

BINARY = Path(sys.argv.pop(1)).resolve()


class Replay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.fixes, self.run, self.out = (self.root / n for n in ("gnss0", "run", "out"))
        self.run.mkdir()
        self.fixes.mkdir()
        (self.run / "run.json").write_text(json.dumps(dict(
            online_vislam=True, gravity_aligned=True, metric_scale=True, completed=True)))
        (self.run / "online_poses.csv").write_text("timestamp_ns," + ",".join(
            "odom_from_body_" + k for k in ("tx", "ty", "tz", "qx", "qy", "qz", "qw")) +
            "\n" + "".join(f"{i*100000000},{0.4*i},0,0,0,0,0,1\n" for i in range(101)))
        (self.fixes / "sensor.yaml").write_text(
            "mode: fix\ntime_offset_s: -0.05\nbody_to_antenna_m: [1, 0, 0]\n")
        self.file = self.fixes / "data.csv"
        self.file.write_text(
            "timestamp_ns,latitude_deg,longitude_deg,height_m,sigma_e_m,sigma_n_m,sigma_u_m,status\n" +
            "".join(f"{i*1000000000+50000000},0,{math.degrees((4*i+1)/6378137)},0,.1,.1,.3,0\n"
                    for i in (0, 1, 2, 3, 4, 8, 9, 10, 11)))

    def replay(self, mode="fix", *options):
        return subprocess.run([BINARY, mode, self.fixes, self.run, self.out, *options],
                              capture_output=True, text=True, check=False)

    def test_causal(self):
        result = self.replay()
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads((self.out / "gnss_summary.json").read_text())
        self.assertEqual(summary["epochs"], 8)
        self.assertFalse(summary["estimate_lever_arm"])
        self.assertEqual(summary["body_to_antenna_m"], [1., 0., 0.])
        self.assertTrue(summary["aligned"])
        with (self.out / "global_poses.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows[0]["timestamp_ns"], "2000000000")
        self.assertTrue(all(int(r["last_gnss_ns"]) <= int(r["timestamp_ns"]) for r in rows))
        self.assertTrue(any(int(r["coasting"]) for r in rows))
        self.assertEqual(rows[-1]["coasting"], "0")
        self.assertAlmostEqual(float(rows[-1]["east_m"]), 39., delta=.01)
        self.assertNotEqual(self.replay().returncode, 0)  # Never overwrite.

    def test_constant_attitude_and_calibration_log(self):
        result = self.replay("fix", "--estimate-gnss-extrinsic")
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads((self.out / "gnss_summary.json").read_text())
        self.assertTrue(summary["estimate_lever_arm"])
        self.assertEqual(summary["motion_recoveries"], 0)
        self.assertEqual(summary["body_to_antenna_m"], [1., 0., 0.])
        self.assertEqual(summary["lever_arm_observable_rank"], 0)
        self.assertAlmostEqual(summary["anchor_ecef_m"][0], 6378137., delta=.01)
        with (self.out / "gnss_events.csv").open() as f:
            last = list(csv.DictReader(f))[-1]
        self.assertEqual(float(last["lever_arm_x_m"]), 1.)
        self.assertEqual(int(last["lever_arm_observable_rank"]), 0)
        self.assertEqual(float(last["recovery_sigma_m"]), 0.)
        self.assertAlmostEqual(float(last["yaw_enu_local_rad"]), 0., delta=1.e-4)

    def test_legacy_camera_axes(self):
        path = self.run / "run.json"
        manifest = json.loads(path.read_text())
        manifest["odometry_gravity_aligned"] = False
        path.write_text(json.dumps(manifest))
        self.assertNotEqual(self.replay().returncode, 0)
        self.assertFalse(self.out.exists())

    def test_invalid_calibration(self):
        path = self.fixes / "sensor.yaml"
        original = path.read_text()
        for extra in ("estimate_lever_arm: 42\n", "lever_arm_prior_sigma_m: 0\n",
                      "lever_arm_prior_sigma_m: .nan\n", "estimate_lever_arm: true\n" * 2):
            path.write_text(original + extra)
            self.assertNotEqual(self.replay().returncode, 0)
            self.assertFalse(self.out.exists())

    def test_nonmetric(self):
        (self.run / "run.json").write_text('{"metric_scale":false}')
        self.assertNotEqual(self.replay().returncode, 0)
        self.assertFalse(self.out.exists())

    def test_raw_satellites(self):
        # Equator and prime meridian. The odometer and antenna move due east
        # along ECEF +Y. Fix mode and WGS84 position fields are absent.
        (self.fixes / "sensor.yaml").write_text(
            "mode: raw\ntime_offset_s: 0\nbody_to_antenna_m: [1, 0, 0]\n")
        light, rotation, carrier = 299792458., 7.2921151467e-5, 1575420000.
        with self.file.open("w", newline="") as f:
            data = csv.writer(f)
            data.writerow(("timestamp_ns,satellite,sx_m,sy_m,sz_m,svx_mps,svy_mps,svz_mps,"
                           "sat_clock_s,sat_drift_sps,pseudorange_m,doppler_hz,carrier_hz,"
                           "sigma_range_m,sigma_rate_mps,code_delay_m,cn0_dbhz").split(","))
            for t in range(11):
                px, py = 6378137., 4. * t + 1.
                for i in range(12):
                    a, e = i * math.pi / 6, .25 + .32 * (i % 4)
                    x, y, z = math.sin(e), math.cos(a) * math.cos(e), math.sin(a) * math.cos(e)
                    radius = 21000000.
                    sx, sy, sz = px + radius*x, py + radius*y, radius*z
                    # Range includes the receiver clock and the rotation of
                    # Earth during propagation. Doppler is positive on approach.
                    pr = radius + rotation/light * (sx*py-sy*px) + 50000. + 2.*t
                    rate = 1000.*x + 996.*y - 1000.*z + 2. + (
                        rotation/light * (1000.*py-1000.*px+4.*sx))
                    data.writerow([t*10**9, f"G{i+1:02d}", sx, sy, sz, 1000, 1000, -1000,
                                   0, 0, pr, -rate * carrier / light, carrier, .5, .1, 0, 45])
        result = self.replay("raw")
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.out / "gnss_events.csv").open() as f:
            epochs = list(csv.DictReader(f))
        self.assertEqual(len(epochs), 11)
        self.assertEqual(epochs[-1]["status"], "fused")
        self.assertEqual(epochs[-1]["satellite_count"], "12")
        self.assertAlmostEqual(float(epochs[-1]["gps_clock_m"]), 50020., delta=.1)
        self.assertAlmostEqual(float(epochs[-1]["clock_drift_mps"]), 2., delta=.01)
        with (self.out / "global_poses.csv").open() as f:
            end = list(csv.DictReader(f))[-1]
        self.assertAlmostEqual(float(end["east_m"]), 39., delta=.05)

    def test_bad_inputs(self):
        self.assertNotEqual(self.replay("raw").returncode, 0)
        self.file.write_text(self.file.read_text() + "42,0,0,0,.1,.1,.3,0\n")
        self.assertNotEqual(self.replay().returncode, 0)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
