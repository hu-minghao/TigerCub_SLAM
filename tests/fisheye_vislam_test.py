"""Exercise both KB4 stereo VI adapters with the same stationary rig."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.ndimage import map_coordinates


def fixture(root):
    # Intersect equidistant rays with a textured wall at Z=4 m. The right
    # camera is offset vertically too, so its measured row cannot be discarded.
    start = 1520621175986840704
    times = [start + i * 50_000_000 for i in range(26)]
    texture = np.random.default_rng(52).integers(0, 256, (384, 384), dtype=np.uint8)
    y, x = (np.indices((320, 320)) - 160.) / 155.
    theta = np.maximum(np.hypot(x, y), 1.e-9)
    scale = np.tan(theta) / theta * 155.
    rig = "version: 1\nimage_mode: auto\n"
    for side in range(2):
        cam = root / f"cam{side}"
        (cam / "data").mkdir(parents=True)
        tx, ty = .1 * side, .025 * side
        u = 192 + (x * scale + tx * 155 / 4) / 2.5
        v = 192 + (y * scale + ty * 155 / 4) / 2.5
        image = map_coordinates(texture, (v, u), order=1)
        image[theta > 1.05] = 0
        source = root / f"image{side}.pgm"
        source.write_bytes(b"P5\n320 320\n255\n" + image.tobytes())
        extrinsic = [1, 0, 0, tx, 0, 1, 0, ty, 0, 0, 1, 0, 0, 0, 0, 1]
        rig += (f"cam{side}:\n  model: kb4\n  resolution: [320, 320]\n"
                "  intrinsics: [155, 155, 160, 160]\n  distortion: [0, 0, 0, 0]\n"
                f"T_body_from_cam{side}: {extrinsic}\n")
        (cam / "sensor.yaml").write_text(
            "distortion_model: equidistant\nresolution: [320, 320]\n"
            "intrinsics: [155, 155, 160, 160]\ndistortion_coefficients: [0, 0, 0, 0]\n"
            f"T_BS: {extrinsic}\n")
        with (cam / "data.csv").open("w") as stream:
            stream.write("#timestamp [ns],filename\n")
            for t in times:
                (cam / "data" / f"{t}.pgm").symlink_to(source)
                stream.write(f"{t},{t}.pgm\n")
    (root / "rig.yaml").write_text(rig)
    imu = root / "imu0"
    imu.mkdir()
    (imu / "sensor.yaml").write_text(
        "T_BS: [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]\n"
        "gyroscope_noise_density: .002\naccelerometer_noise_density: .03\n"
        "gyroscope_random_walk: .00002\naccelerometer_random_walk: .003\n")
    with (imu / "data.csv").open("w") as stream:
        for t in range(start - 50_000_000, times[-1] + 50_000_000, 5_000_000):
            stream.write(f"{t},.01,-.02,.04,0,0,-9.81\n")
    return times


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def run(exe, root):
    times = fixture(root)
    configs = Path(__file__).resolve().parents[1] / "config"
    vi = ["--config", configs / "vislam-online-calibration.yaml"]
    folders = ["--calibration", root / "rig.yaml", "--left-dir", root / "cam0/data",
               "--right-dir", root / "cam1/data"]
    stamps = ["--timestamps", root / "cam0/data.csv"]
    imu = ["--imu-root", root]
    mav = ["--euroc-dir", root]
    for name, args in [("mav", mav), ("folders", folders + stamps + imu +
                                      ["--log-level", "off", "--image-mode", "auto"])]:
        out = root / name
        subprocess.run([exe, *args, *vi, "--ba-window", "8", "--ba-iterations", "4",
                        "--output", out, "--no-gui", "--offline-imu",
                        "--record-online-odometry"], check=True)
        m = json.loads((out / "run.json").read_text())
        assert m["completed"] and m["frames"] == len(times)
        assert m["image_processing"] == "raw" and m["factor_kind"] == "model_pixel"
        assert m["left_coordinate_domain"] == m["right_coordinate_domain"] == "raw_sensor_pixel"
        assert m["pose_frame"] == "physical_cam0" and m["online_vislam"]
        assert m["vislam_window_hz"] == 10 and m["online_preintegration"] == "tangent"
        states = rows(out / "vislam.csv")
        assert [int(r["timestamp_ns"]) for r in states] == times[1:]
        assert states[-1]["status"] == "fused" and int(states[-1]["pixel_factors"]) > 0
        assert any(r["has_prior"] == "1" for r in states)
        assert {r["latest_only"] for r in states if r["status"] == "fused"} == {"0", "1"}
        packets = rows(out / "imu_odometry.csv")
        assert packets and len({r["segment"] for r in packets}) == 1
        assert np.all(np.diff([int(r["timestamp_ns"]) for r in packets]) == 5_000_000)

    # Repeat on the native KB4 model through the causal history and the
    # final multiview solver. A horizontal-disparity shortcut is invalid.
    out = root / "history"
    out.mkdir()
    for name in ("multiview_right_yaw.csv", "stereo_pitch.json"):
        (out / name).write_text("stale data")
    subprocess.run([exe, *mav, "--config", configs / "vislam-accuracy-fisheye.yaml",
                    "--stereo-cycle", "--ba-window", "8", "--ba-iterations", "4",
                    "--record-online-odometry", "--no-gui", "--offline-imu",
                    "--imu", "--imu-solver", "multiview", "--imu-rounds", "1",
                    "--global-iterations", "3", "--output", out], check=True)
    report = json.loads((out / "run.json").read_text())
    assert report["completed"] and report["frames"] == len(times)
    assert report["image_processing"] == "raw" and report["factor_kind"] == "model_pixel"
    assert report["multiview_odometry"] and report["inertial_ba"]
    assert report["synchronized_replay_mapping"]
    if (out / "landmark_creation.csv").exists():
        for birth in rows(out / "landmark_creation.csv"):
            assert birth["status"] not in {"busy", "budget_busy"}
            if birth["status"] == "applied":
                assert birth["keyframe"] == birth["applied_frame"]
    assert report["inertial_solver"] == "multiview" and report["gravity_aligned"]
    assert not report["stereo_pitch_calibration"] and report["multiview_right_yaw_sigma_rad"] == 0
    assert not (out / "multiview_right_yaw.csv").exists()
    assert not (out / "stereo_pitch.json").exists()
    history = rows(out / "metric_history.csv")
    first = int(history[0]["frame"])
    assert first > 0
    for filename in ("online_poses.csv", "online_odometry.csv"):
        assert [int(r["timestamp_ns"]) for r in rows(out / filename)] == times[first:]
    assert any(r["status"] == "optimized" and int(r["supported"]) >= 10 for r in history)
    stages = rows(out / "multiview.csv")
    assert {r["stage"] for r in stages} >= {"metric", "links", "alignment", "projection", "refinement"}
    assert all(int(r["pixels"]) >= 30 for r in stages)
    body = rows(out / "trajectory_imu.csv")
    assert len(body) == len(times)
    xyz = np.asarray([[float(row[k]) for k in ("tx", "ty", "tz")] for row in body])
    assert np.linalg.norm(xyz - xyz[0], axis=1).max() < .01

    # With the IMU still present, the visual configuration must stay visual.
    visual = root / "visual"
    subprocess.run([exe, *mav, "--config", configs / "visual.yaml",
                    "--image-mode", "auto", "--output", visual, "--no-gui",
                    "--max-frames", "5"], check=True)
    m = json.loads((visual / "run.json").read_text())
    assert m["image_processing"] == "raw" and not m["online_vislam"]
    assert not (visual / "imu_odometry.csv").exists()

    wrong_clock = root / "relative.csv"
    wrong_clock.write_text("".join(f"{t - times[0]},{t}.pgm\n" for t in times))
    for args, error in [
        (mav + vi + ["--image-mode", "rectified"], "fisheye"),
        (mav + vi + imu, "--imu-root"),
        (folders + stamps + vi, "--imu-root"),
        (folders + ["--fps", "20"] + vi + imu, "--timestamps"),
        (folders + ["--timestamps", wrong_clock] + vi + imu, "do not overlap"),
        (folders + stamps + imu + ["--config", configs / "visual.yaml"], "online VISLAM"),
    ]:
        result = subprocess.run([exe, *args, "--output", root / "bad", "--no-gui"],
                                capture_output=True, text=True)
        assert result.returncode != 0 and error in result.stderr, result.stderr


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        run(sys.argv[1], Path(directory))
