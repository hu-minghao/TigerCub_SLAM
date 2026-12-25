"""Only rectified left images and genuine body-axis measurements enter KITTI VIO."""
import csv
import io
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_euroc as euroc
from prepare_kitti_vio import TRUTH, prepare
from compare_vislam_repeats import compare


class KittiVioTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "visual"
        self.raw = self.root / "measurements.zip"
        self.calib = self.root / "calibration.zip"
        self.target = self.root / "mono"
        left = self.source / "cam0"
        (left / "data").mkdir(parents=True)
        (left / "sensor.yaml").write_text("resolution: [16, 12]\nintrinsics: [8, 8, 7, 5]\n")
        (left / "data.csv").write_text("0,000000.png\n103100000,000001.png\n205300000,000002.png\n")
        for i in range(3):
            self.assertTrue(cv2.imwrite(str(left / f"data/{i:06d}.png"), np.zeros((12, 16), np.uint8)))
        ref = self.source / "state_groundtruth_estimate0"
        ref.mkdir()
        (ref / "data.csv").write_text("0,0,0,0,1,0,0,0\n103100000,1,0,0,1,0,0,0\n"
                                      "205300000,2,0,0,1,0,0,0\n")
        with ZipFile(self.calib, "w") as z:
            z.writestr("2011_10_03/calib_cam_to_cam.txt",
                       "R_rect_00: 0 -1 0 1 0 0 0 0 1\nS_rect_00: 16 12\n"
                       "P_rect_00: 8 0 7 0 0 8 5 0 0 0 1 0\n"
                       "S_rect_01: 16 12\nP_rect_01: 8 0 7 -4 0 8 5 0 0 0 1 0\n")
            z.writestr("2011_10_03/calib_velo_to_cam.txt", "R: 1 0 0 0 1 0 0 0 1\nT: 0 2 0\n")
            z.writestr("2011_10_03/calib_imu_to_velo.txt", "R: 1 0 0 0 1 0 0 0 1\nT: 1 0 0\n")
        self.raw_zip()

    def raw_zip(self, times=(90, 110, 100, 110, 300, 310), conflict=False):
        prefix = "2011_10_03/2011_10_03_drive_0027_extract/"
        def stamps(values):
            return "".join(f"2011-10-03 12:00:00.{t:09d}\n" for t in values)
        with ZipFile(self.raw, "w") as z:
            z.writestr(prefix + "image_00/timestamps.txt",
                       stamps([5, 100000043, 203100043, 305300043, 407300043]))
            z.writestr(prefix + "oxts/timestamps.txt", stamps([t * 1000000 for t in times]))
            for i, t in enumerate(times):
                row = ["unused"] * 30
                row[11:14] = [str(t), "0.2", "9.8"]
                row[17:20] = ["0.1", "-0.3", "2" if conflict and i == 3 else "-0.8"]
                z.writestr(prefix + f"oxts/data/{i:010d}.txt", " ".join(row))

    def run_adapter(self, **kwargs):
        return prepare(self.source, self.raw, self.calib, self.target, **kwargs)

    def right_camera(self):
        from shutil import copytree
        right = self.source / "cam1"
        copytree(self.source / "cam0", right)
        return right

    def test_stereo_extrinsics_and_timeline(self):
        right = self.right_camera()
        self.run_adapter(stereo=True)
        self.assertTrue((self.target / "cam1/data").samefile(right / "data"))
        self.assertEqual((self.target / "cam0/data.csv").read_bytes(),
                         (self.target / "cam1/data.csv").read_bytes())
        bc0 = euroc.read_calibration(self.target / "cam0/sensor.yaml")
        bc1 = euroc.read_calibration(self.target / "cam1/sensor.yaml")
        expected = np.eye(4)
        expected[0, 3] = .5
        np.testing.assert_allclose(np.linalg.inv(bc0) @ bc1, expected, atol=1.e-10)

    def test_add_only_right_to_existing_vio(self):
        self.run_adapter()
        sensor = self.target / "gnss0"
        sensor.mkdir()
        (sensor / "data.csv").write_text("retained")
        original = {p: p.read_bytes() for p in self.target.rglob("*") if p.is_file()}
        self.right_camera()
        self.run_adapter(add_right=True)
        self.assertTrue((self.target / "cam1/sensor.yaml").is_file())
        for p, data in original.items():
            self.assertEqual(p.read_bytes(), data)
        with self.assertRaises(FileExistsError):
            self.run_adapter(add_right=True)

    def test_wrong_right_stream_is_rejected(self):
        right = self.right_camera()
        with self.assertRaisesRegex(ValueError, "right|cam1"):
            self.run_adapter(stereo=True, right_images=self.source / "cam0/data")
        (right / "data.csv").write_text("0,000000.png\n103100001,000001.png\n205300000,000002.png\n")
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.run_adapter(stereo=True)
        self.assertFalse(self.target.exists())

    def test_add_right_rejects_different_adapter(self):
        self.run_adapter()
        self.right_camera()
        (self.target / "cam0/data.csv").write_text("0,000000.png\n")
        with self.assertRaisesRegex(ValueError, "cam0"):
            self.run_adapter(add_right=True)
        self.assertFalse((self.target / "cam1").exists())

    def test_optional_oxts_fixes_are_isolated(self):
        from prepare_kitti_gnss import prepare_fixes
        self.run_adapter()
        imu = self.target / "imu0/data.csv"
        before = imu.read_bytes()
        sensor = self.target / "gnss0"
        self.assertFalse(sensor.exists())
        prefix = "2011_10_03/2011_10_03_drive_0027_extract/oxts/"
        with ZipFile(self.raw, "w") as z:
            times = [0, 10, 200, 200, 600, 400]
            z.writestr(prefix + "timestamps.txt", "".join(
                f"2011-10-03 12:00:00.{t:03d}000000\n" for t in times))
            for i, t in enumerate(times):
                fields = ["unused"] * 30
                fields[:3] = ["49", "8", str(100 + t)]
                fields[23] = "0.1"
                fields[25:28] = ["4", "7", "0" if t == 400 else "5"]
                z.writestr(prefix + f"data/{i:010d}.txt", " ".join(fields))
        stats = prepare_fixes(self.raw, sensor)
        self.assertEqual(stats["epochs"], 4)
        self.assertEqual(stats["invalid"], 1)
        with (sensor / "data.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([float(r["height_m"]) for r in rows], [100, 300, 500, 700])
        self.assertEqual(int(rows[2]["status"]), -1)
        with (sensor / "receiver.csv").open() as f:
            quality = list(csv.DictReader(f))
        self.assertEqual([r["timestamp_ns"] for r in quality],
                         [r["timestamp_ns"] for r in rows])
        self.assertEqual(float(rows[0]["sigma_e_m"]), .5)
        self.assertEqual(float(quality[0]["position_accuracy_m"]), .1)
        self.assertEqual(int(quality[0]["satellite_count"]), 7)
        self.assertEqual(int(quality[2]["position_mode"]), 0)
        legacy = self.root / "legacy_fixes"
        legacy.mkdir()
        original = (sensor / "data.csv").read_bytes()
        (legacy / "data.csv").write_bytes(original)
        with self.assertRaises(ValueError):
            prepare_fixes(self.raw, legacy, rate=1, receiver_only=True)
        self.assertFalse((legacy / "receiver.csv").exists())
        prepare_fixes(self.raw, legacy, receiver_only=True)
        self.assertEqual((legacy / "data.csv").read_bytes(), original)
        self.assertEqual((legacy / "receiver.csv").read_bytes(),
                         (sensor / "receiver.csv").read_bytes())
        with self.assertRaises(FileExistsError):
            prepare_fixes(self.raw, legacy, receiver_only=True)
        self.assertEqual(imu.read_bytes(), before)
        with self.assertRaises(FileExistsError):
            prepare_fixes(self.raw, sensor)

    def test_real_timestamps_body_axes_and_lever_arm(self):
        stats = self.run_adapter()
        self.assertEqual((stats["frames"], stats["duplicates"], stats["imu_packets"]), (3, 1, 5))
        self.assertFalse((self.target / "cam1").exists())
        self.assertTrue((self.target / "cam0/data").samefile(self.source / "cam0/data"))
        times = euroc.read_camera_times(self.target)
        self.assertEqual(times[0] % 1000000000, 100000043)
        np.testing.assert_array_equal(np.diff(times), [103100000, 102200000])
        with (self.target / "imu0/data.csv").open() as stream:
            packets = [row for row in csv.reader(stream) if row[0][0] != "#"]
        self.assertEqual([int(p[0]) % 1000000000 for p in packets],
                         [90000000, 100000000, 110000000, 300000000, 310000000])
        np.testing.assert_allclose(np.array(packets[1][1:], float), [.1, -.3, -.8, 100, .2, 9.8])
        body_from_camera = euroc.read_calibration(self.target / "cam0/sensor.yaml")
        np.testing.assert_allclose(body_from_camera[:3, 3], [-1, -2, 0], atol=1e-10)
        np.testing.assert_array_equal(euroc.read_calibration(self.target / "imu0/sensor.yaml"), np.eye(4))
        _, positions, rotations = euroc.read_truth(self.target, times, body=True)
        np.testing.assert_allclose(positions[0], [-2, 1, 0], atol=1e-10)
        np.testing.assert_allclose(rotations[0] @ body_from_camera[:3, :3], np.eye(3), atol=1e-10)
        with self.assertRaises(FileExistsError):
            self.run_adapter()

    def test_truth_optional(self):
        self.run_adapter(reference=False)
        self.assertFalse((self.target / "state_groundtruth_estimate0").exists())

    def test_reject_low_rate_conflicts_and_wrong_drive(self):
        self.raw_zip(times=(50, 150, 250, 350))
        with self.assertRaisesRegex(ValueError, "100 Hz"):
            self.run_adapter()
        self.raw_zip(conflict=True)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            self.run_adapter()
        self.raw_zip()
        (self.source / "cam0/data.csv").write_text("0,000000.png\n110000000,000001.png\n212000000,000002.png\n")
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.run_adapter()
        self.assertFalse(self.target.exists())

    def test_download_ranges_and_crc(self):
        import fetch_kitti00_imu as fetch
        data = self.raw.read_bytes()
        split = data.index(b"PK\x01\x02")
        digest = lambda b: hashlib.sha256(b).hexdigest()
        ranges = [(0, split - 1, digest(data[:split])),
                  (split, len(data) - 1, digest(data[split:]))]
        def response(request, timeout):
            header = request.get_header("Range")
            self.assertTrue(header.startswith("bytes="))
            first, last = map(int, header[6:].split("-"))
            body = io.BytesIO(data[first:last + 1])
            body.status = 206
            return body
        with patch.object(fetch, "urlopen", response):
            out = self.root / "subset.zip"
            fetch.subset(out, ranges)
            with ZipFile(out) as z:
                self.assertEqual(len(z.namelist()), 8)
                self.assertIsNone(z.testzip())
            with self.assertRaisesRegex(ValueError, "checksum"):
                fetch.subset(self.root / "bad.zip", [(0, 2, digest(b"bad"))])

    def test_evaluation_uses_camera_clock_and_keeps_metric_scale(self):
        self.run_adapter()
        run = self.root / "results"
        run.mkdir()
        t0 = int(euroc.read_camera_times(self.target)[0])
        n, step, shift = 45, 103600000, 55000000
        times = np.arange(n) * step + t0
        (self.target / "cam0/data.csv").write_text("".join(
            f"{t},{i:06d}.png\n" for i, t in enumerate(times)))
        def pose(i):
            return f"{i},{i * i * .03},0,0,0,0,1"
        (self.target / TRUTH / "data.csv").write_text("".join(
            f"{t},{i},{i*i*.03},0,1,0,0,0\n" for i, t in enumerate(times)))
        (run / "run.json").write_text(json.dumps(dict(
            mode="monocular", frames=n, completed=True, online_vislam=True,
            metric_scale=True, gravity_aligned=True, inertial_ba=False, loop_model="off")))
        headers = [f"{name}_from_body_{k}" for name in ("odom", "map")
                   for k in "tx ty tz qx qy qz qw".split()]
        (run / "online_poses.csv").write_text("timestamp_ns," + ",".join(headers) + "\n" +
            "".join(f"{t},{pose(i)},{pose(1.1 * i)}\n" for i, t in enumerate(times)))
        (run / "vislam.csv").write_text("timestamp_ns,offset_ns,status\n" +
            "".join(f"{t},{shift},fused\n" for t in times))
        (run / "imu_odometry.csv").write_text("timestamp_ns,segment,last_update_ns,px,py,pz,qx,qy,qz,qw\n" +
            "".join(f"{t+shift},1,{t+shift},{pose(i)}\n" for i, t in enumerate(times)))
        result = compare(self.target, [run], [], include_imu=True, kitti=True)
        odom, scaled, packets = result["native"]
        self.assertEqual(odom["pairs_2s"], n - 19)
        self.assertAlmostEqual(odom["ate_cm"], 0)
        self.assertGreater(scaled["ate_cm"], 10)
        all_packets = result["continuity"]["results"]["imu_packets"]["all_packets"]
        self.assertEqual(all_packets["samples"], n)
        self.assertAlmostEqual(all_packets["ate_cm"], 0)
        (run / "gnss_summary.json").write_text(json.dumps(dict(
            mode="fix", aligned=True, poses=n-2, coasting=0)))
        (run / "global_poses.csv").write_text(
            "timestamp_ns,last_gnss_ns,coasting,east_m,north_m,up_m,qx,qy,qz,qw\n" +
            "".join(f"{t},{t},0,{pose(i)}\n" for i, t in enumerate(times) if i >= 2))
        result = compare(self.target, [run], [], kitti=True, include_gnss=True)
        self.assertEqual(result["online"]["samples"], n - 2)
        self.assertEqual(result["native"][-1]["method"], "tiger/gnss-fix")
        self.assertAlmostEqual(result["native"][-1]["ate_cm"], 0)
        manifest = json.loads((run / "run.json").read_text())
        manifest["mode"] = "stereo"
        (run / "run.json").write_text(json.dumps(manifest))
        right = self.target / "cam1"
        right.mkdir()
        (right / "data.csv").write_bytes((self.target / "cam0/data.csv").read_bytes())
        result = compare(self.target, [run], [], kitti=True, include_gnss=True)
        self.assertEqual(result["online"]["samples"], n-2)
        self.assertAlmostEqual(result["native"][-1]["ate_cm"], 0)
        (right / "data.csv").write_text("1,000000.png\n")
        with self.assertRaisesRegex(ValueError, "cam1"):
            compare(self.target, [run], [], kitti=True, include_gnss=True)


if __name__ == "__main__":
    unittest.main()
