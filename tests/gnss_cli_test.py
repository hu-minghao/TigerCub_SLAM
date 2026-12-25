"""Check GNSS mode dispatch without parsing images, starting Qt or contacting a map service."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

BINARY = Path(sys.argv.pop(1)).resolve()
GUI = sys.argv.pop(1) == "ON"
ROOT = Path(__file__).resolve().parents[1]


class GnssLaunch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dataset = Path(tmp.name) / "mav0"
        self.sensor = self.dataset / "gnss0"
        self.sensor.mkdir(parents=True)
        (self.dataset / "cam0").symlink_to(ROOT / "data/adapters/kitti00/mav0/cam0")
        self.out = Path(tmp.name) / "unused"

    def sensor_mode(self, mode):
        (self.sensor / "sensor.yaml").write_text(
            f"mode: {mode}\ntime_offset_s: 0\nbody_to_antenna_m: [0, 0, 0]\n")
        if mode == "raw":
            csv = ("timestamp_ns,satellite,sx_m,sy_m,sz_m,svx_mps,svy_mps,svz_mps,"
                   "sat_clock_s,sat_drift_sps,pseudorange_m,doppler_hz,carrier_hz,"
                   "sigma_range_m,sigma_rate_mps,code_delay_m,cn0_dbhz\n"
                   "10,G01,21000000,9000000,3000000,0,0,0,0,0,20000000,0,1575420000,1,.1,6,45\n")
        else:
            csv = ("timestamp_ns,latitude_deg,longitude_deg,height_m,sigma_e_m,sigma_n_m,"
                   "sigma_u_m,status\n10,48,8,100,.4,.4,.8,0\n")
        (self.sensor / "data.csv").write_text(csv)

    def launch(self, *options, expect=True, kitti=True):
        profile = ["--kitti00-vio"] if kitti else []
        run = subprocess.run(
            [ROOT / "scripts/run_vislam_accuracy.sh", *profile, "--check-config",
             *options, self.dataset, self.out], text=True, capture_output=True,
            env=dict(os.environ, TIGER_VSLAM_BIN=str(BINARY)), timeout=10)
        self.assertEqual(run.returncode == 0, expect, run.stderr)
        self.assertFalse(self.out.exists())
        return run.stdout

    def test_camera_dispatch(self):
        self.sensor_mode("fix")
        self.assertIn("camera=mono", self.launch("--gvins"))
        self.launch("--stereo", "--gvins", expect=False)
        (self.dataset / "cam1").symlink_to(ROOT / "data/adapters/kitti00/mav0/cam1")
        self.assertIn("accel_noise_scale=10 ", self.launch("--monocular"))
        self.assertIn("accel_noise_scale=10 ", self.launch("--monocular", "--gvins"))
        self.assertIn("accel_noise_scale=10 ",
                      self.launch("--stereo", "--gvins", "--gnss-joint"))
        self.assertIn("accel_noise_scale=10 ",
                      self.launch("--monocular", "--gvins", "--gnss-joint"))
        self.launch("--monocular", "--stereo", "--gvins", expect=False)
        for mode in ("fix", "raw"):
            self.sensor_mode(mode)
            for flag, camera in (("--monocular", "mono"), ("--stereo", "stereo")):
                for kitti in (True, False):
                    with self.subTest(mode=mode, flag=flag, kitti=kitti):
                        out = self.launch(flag, "--gvins", kitti=kitti)
                        self.assertIn("camera=" + camera, out)
                        self.assertIn("gnss_mode=" + mode, out)
                        if kitti:
                            self.assertIn("loop_model=off", out)
                            self.assertIn("imu_solver=off", out)
                            self.assertIn("gravity_aligned_odometry=true", out)
                            if camera == "stereo":
                                self.assertIn("deterministic_vi_replay=true", out)
                        if GUI:
                            self.launch(flag, "--gui", "--gnss", mode, "--gnss-map",
                                        "offline", kitti=kitti)
        self.assertIn("gnss_mode=off", self.launch("--stereo"))
        self.assertIn("camera=stereo", self.launch("--stereo", "--kitti00-vio", "--gvins", kitti=False))

    def test_optional_receiver(self):
        self.assertIn("gnss_mode=off", self.launch())
        self.launch("--gvins", expect=False)
        for mode in ("fix", "raw"):
            self.sensor_mode(mode)
            self.assertIn("gnss_mode=off", self.launch())
            output = self.launch("--gvins")
            self.assertIn(f"gnss_mode={mode}", output)
            self.assertIn("online_vislam=true", output)
            self.assertIn("online_preintegration=tangent", output)
            self.assertIn(f"gnss_mode={mode}", self.launch("--gnss", mode))
            self.launch("--gvins", "--gnss", mode, expect=False)
            other = "raw" if mode == "fix" else "fix"
            self.launch("--gnss", other, expect=False)

    def test_extrinsic_selection(self):
        (self.dataset / "cam1").symlink_to(ROOT / "data/adapters/kitti00/mav0/cam1")
        self.launch("--estimate-gnss-extrinsic", expect=False)
        self.launch("--gnss-joint", expect=False)
        for mode in ("fix", "raw"):
            self.sensor_mode(mode)
            for camera in ("--monocular", "--stereo"):
                self.assertIn("estimate_lever_arm=false", self.launch(camera, "--gvins"))
                self.assertIn("gnss_joint_viba=true", self.launch(
                    camera, "--gvins", "--gnss-joint", "--estimate-gnss-extrinsic"))
                self.assertIn("estimate_lever_arm=true", self.launch(
                    camera, "--gvins", "--estimate-gnss-extrinsic"))
                out = self.launch(camera, "--gvins", "--gnss-joint",
                                  "--calibrate-camera-imu", "--estimate-gnss-extrinsic")
                for key in ("online_calibration", "estimate_extrinsic_rotation",
                            "estimate_extrinsic_translation", "estimate_time_offset"):
                    self.assertIn(f"{key}=true", out)
                self.assertIn("estimate_time_offset=false", self.launch(
                    camera, "--gvins", "--calibrate-camera-imu", "--fixed-imu-offset"))
            self.launch("--gvins", "--estimate-gnss-extrinsic",
                        "--fixed-gnss-extrinsic", expect=False)
            with (self.sensor / "sensor.yaml").open("a") as f:
                f.write("estimate_lever_arm: true\nlever_arm_prior_sigma_m: 0.15\n")
            self.assertIn("estimate_lever_arm=true", self.launch("--gvins"))
            self.assertIn("estimate_lever_arm=false", self.launch(
                "--gvins", "--fixed-gnss-extrinsic"))

    def test_map_needs_gui_and_gnss(self):
        self.sensor_mode("fix")
        self.launch("--gvins", "--gnss-map", "osm", expect=False)
        if GUI:
            self.launch("--gui", "--gnss-map", "offline", expect=False)
            for source in ("auto", "offline", "osm"):
                self.launch("--gui", "--gvins", "--gnss-map", source)
            self.launch("--gui", "--gvins", "--gnss-map", self.out, expect=False)


if __name__ == "__main__":
    unittest.main()
