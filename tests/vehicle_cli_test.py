"""Exercise the full vehicle VI driver, without opening a window or replaying data."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(sys.argv.pop(1)).resolve()


class VehicleConfig(unittest.TestCase):
    def test_direct_mono_vi_runtime(self):
        # The viewer can open an indexed bag directly, bypassing the shell driver.
        env = os.environ.copy()
        env.pop("OPENCV_OPENCL_RUNTIME", None)
        env.pop("OPENCV_OPENCL_DEVICE", None)

        def runtime(*flags, history="async", camera="mono"):
            mode = ["--monocular"] if camera == "mono" else ["--stereo-cycle"]
            if history:
                mode += ["--config", ROOT / f"config/vislam-vehicle-{camera}.yaml",
                         "--history-mode", history]
            output = subprocess.check_output(
                [BINARY, "--euroc-dir", ROOT / "data/adapters/kitti00/mav0",
                 *mode, "--no-gui", "--check-config", *flags],
                env=env, text=True, timeout=10)
            config = dict(token.split("=", 1) for token in output.split() if "=" in token)
            return config["opencv_opencl_runtime"]

        self.assertEqual(runtime(), "disabled")
        self.assertEqual(runtime("--offline-imu"), "default")
        self.assertEqual(runtime("--no-realtime-priority"), "default")
        self.assertEqual(runtime(history="sync"), "default")
        self.assertEqual(runtime(history=None), "default")  # Pure visual.
        self.assertEqual(runtime(camera="stereo"), "default")
        env["OPENCV_OPENCL_DEVICE"] = "custom-device"
        self.assertEqual(runtime(), "configured")
        del env["OPENCV_OPENCL_DEVICE"]
        env["OPENCV_OPENCL_RUNTIME"] = "custom-runtime"
        self.assertEqual(runtime(), "configured")
        env["OPENCV_OPENCL_RUNTIME"] = "disabled"
        self.assertEqual(runtime(history="sync"), "disabled")

    def launch(self, *opts, valid=True):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            result = subprocess.run(
                [ROOT / "scripts/run_vislam_accuracy.sh", *opts, "--check-config",
                 ROOT / "data/adapters/kitti00/mav0", output],
                env=dict(os.environ, TIGER_VSLAM_BIN=str(BINARY)), timeout=10,
                text=True, capture_output=True)
            self.assertEqual(result.returncode == 0, valid, result.stderr)
            self.assertFalse(output.exists())
            return dict(token.split("=", 1) for token in result.stdout.split() if "=" in token)

    def test_vehicle_backend(self):
        for profile, offset in (("--kitti00-vislam", "0.055"), ("--vehicle-vi", "0")):
            for camera in ("mono", "stereo"):
                args = [] if camera == "mono" else ["--stereo"]
                with self.subTest(profile=profile, camera=camera):
                    actual = self.launch(profile, *args)
                    expected = dict(camera=camera, online_vislam="true", imu_solver="multiview",
                                    multiview_odometry="true", async_history="true",
                                    loop_model="4dof", gravity_aligned_odometry="true",
                                    vehicle_motion="true", imu_offset_s=offset,
                                    estimate_time_offset="false", gnss_mode="off",
                                    rolling_shutter="false")
                    self.assertEqual({k: actual[k] for k in expected}, expected)

    def test_switches_are_independent(self):
        actual = self.launch("--kitti00-vislam", "--loop-model", "off", "--online-only",
                             "--imu-offset-s", "-0.02", "--history-mode", "sync",
                             "--track-outliers")
        self.assertEqual(actual["imu_solver"], "off")
        self.assertEqual(actual["loop_model"], "off")
        self.assertEqual(actual["imu_offset_s"], "-0.02")
        self.assertEqual(actual["async_history"], "false")
        self.assertEqual(actual["multiview_odometry"], "true")
        self.assertEqual(actual["track_ray_check"], "true")
        self.assertEqual(actual["track_outliers"], "true")
        self.assertEqual(actual["rolling_shutter"], "false")
        other = self.launch("--vehicle-vi", "--loop-model", "se3", "--calibrate-camera-imu")
        self.assertEqual(other["loop_model"], "se3")
        self.assertEqual(other["online_calibration"], "true")
        self.assertEqual(other["estimate_time_offset"], "true")
        fixed_clock = self.launch("--kitti00-vislam", "--monocular",
                                  "--calibrate-camera-imu", "--fixed-imu-offset")
        self.assertEqual(fixed_clock["online_calibration"], "true")
        self.assertEqual(fixed_clock["estimate_time_offset"], "false")
        self.assertEqual(fixed_clock["imu_offset_s"], "0.055")
        for flag in ("--worldcode", "--kitti00-vio"):
            self.launch("--kitti00-vislam", flag, valid=False)
            self.launch(flag, "--kitti00-vislam", valid=False)
        self.launch("--vehicle-vi", "--kitti00-vislam", valid=False)

    def test_window_size(self):
        self.assertEqual(self.launch("--ba-window", "5", "--kitti00-vislam")[
            "multiview_odometry"], "true")
        self.launch("--kitti00-vislam", "--ba-window", "1", valid=False)
        self.launch("--kitti00-vislam", "--ba-window", "5.5", valid=False)
        # Inspect the forwarded argument, including whether the preset
        # silently overrides it later in the command.
        for flags, expected in ((["--kitti00-vislam", "--ba-window", "5"], "5"),
                                (["--kitti00-vio"], "7"), (["--monocular"], "8")):
            forwarded = subprocess.check_output(
                [ROOT / "scripts/run_vislam_accuracy.sh", *flags, "--check-config",
                 ROOT / "data/adapters/kitti00/mav0", "unused"],
                env=dict(os.environ, TIGER_VSLAM_BIN="/bin/echo"), timeout=10, text=True).split()
            self.assertEqual(forwarded.count("--ba-window"), 1)
            self.assertEqual(forwarded[forwarded.index("--ba-window") + 1], expected)

    def test_vehicle_mount(self):
        for mount, ok in (
            ("forward_imu: [0, 1, 0], axle_imu_m: [0.4, 1.2, -0.1], sigma_mps: 0.15", True),
            ("forward_imu: [1, 0, 0], sigma_mps: 0.1", True),
            ("forward_imu: [0, 0, 0], sigma_mps: 0.1", False),
            ("forward_imu: [0, 1], sigma_mps: 0.1", False),
            ("forward_imu: [1, 0, 0], sigma_mps: -0.1", False),
            ("forward_imu: [1, 0, 0], sigma_mps: 0.1, lever: [0, 0, 1]", False),
            ("sigma_mps: 0.1", False),
        ):
            with self.subTest(mount=mount), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "vehicle.yaml"
                path.write_text("use_imu: true\nvehicle_motion: true\nmultiview_odometry: true\n"
                                "vehicle_velocity: {" + mount + "}\n")
                result = subprocess.run(
                    [BINARY, "--euroc-dir", ROOT / "data/adapters/kitti00/mav0",
                     "--config", path, "--monocular", "--check-config",
                     "--output", Path(temp) / "out"], timeout=10,
                    capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, ok, result.stderr)
                if ok:
                    self.assertIn("vehicle_velocity=true", result.stdout)

    def test_mono_map_matching_overrides(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "mono.yaml"
            args = [BINARY, "--euroc-dir", ROOT / "data/adapters/kitti00/mav0",
                    "--config", path, "--monocular", "--check-config",
                    "--output", Path(temp) / "out"]
            path.write_text("use_imu: true\n")
            self.assertIn("mono_map_matching=false", subprocess.check_output(
                args, text=True, timeout=10))
            path.write_text("use_imu: true\nmono_map_matching: true\n")
            self.assertIn("mono_map_matching=true", subprocess.check_output(
                args, text=True, timeout=10))
            self.assertIn("mono_map_matching=false", subprocess.check_output(
                args + ["--no-mono-map-matching"], text=True, timeout=10))
            for contents in ("use_imu: false\nmono_map_matching: true\n",
                             "use_imu: true\nmono_map_matching: bad\n",
                             "use_imu: true\nmono_map_matching: true\nmono_map_matching: true\n"):
                path.write_text(contents)
                result = subprocess.run(args, capture_output=True, text=True, timeout=10)
                self.assertNotEqual(result.returncode, 0, contents)
                self.assertIn("mono_map_matching", result.stderr)

    def test_spatial_keyframes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "spatial.yaml"
            args = [BINARY, "--euroc-dir", ROOT / "data/adapters/kitti00/mav0",
                    "--config", path, "--monocular", "--check-config",
                    "--output", Path(temp) / "out"]
            path.write_text("use_imu: true\nspatial_keyframes: true\n")
            self.assertIn("spatial_keyframes=true", subprocess.check_output(
                args, text=True, timeout=10))
            self.assertIn("spatial_keyframes=false", subprocess.check_output(
                args + ["--no-spatial-keyframes"], text=True, timeout=10))
            for contents in ("use_imu: false\nspatial_keyframes: true\n",
                             "use_imu: true\nspatial_keyframes: bad\n",
                             "use_imu: true\nspatial_keyframes: true\nspatial_keyframes: true\n"):
                path.write_text(contents)
                result = subprocess.run(args, capture_output=True, text=True, timeout=10)
                self.assertNotEqual(result.returncode, 0, contents)
                self.assertIn("spatial_keyframes", result.stderr)
        self.assertEqual(self.launch("--vehicle-vi", "--stereo", "--spatial-keyframes")
                         ["spatial_keyframes"], "true")
        actual = self.launch("--kitti00-vislam", "--mono-map-matching", "--no-spatial-keyframes")
        self.assertEqual(actual["mono_map_matching"], "true")
        self.assertEqual(actual["spatial_keyframes"], "false")

    def test_road_is_monocular(self):
        actual = self.launch("--kitti00-vislam")
        self.assertEqual(actual["vehicle_ground"], "true")
        self.assertEqual(actual["mono_map_matching"], "false")
        self.assertEqual(self.launch("--kitti00-vislam", "--mono-map-matching")["mono_map_matching"],
                         "true")
        self.assertEqual(actual["track_outliers"], "true")
        self.assertEqual(actual["track_ray_check"], "true")
        self.assertEqual(actual["vehicle_velocity"], "false")
        disabled = self.launch("--vehicle-vi", "--no-vehicle-ground", "--no-track-outliers")
        self.assertEqual(disabled["vehicle_ground"], "false")
        self.assertEqual(disabled["track_outliers"], "false")
        self.assertEqual(self.launch("--kitti00-vio")["vehicle_motion"], "false")
        self.assertEqual(self.launch("--kitti00-vislam", "--stereo")["vehicle_ground"], "false")
        self.launch("--kitti00-vislam", "--stereo", "--vehicle-ground", valid=False)
        self.launch("--kitti00-vislam", "--stereo", "--mono-map-matching", valid=False)
        self.launch("--kitti00-vio", "--vehicle-ground", valid=False)


if __name__ == "__main__":
    unittest.main()
