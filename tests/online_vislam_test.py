"""Synthetic stationary rig with a 1 ms clock shift, then an IMU gap."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def rows(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def run(exe, demo, root):
    configs = Path(__file__).resolve().parents[1] / "config"
    start = 1403636631763555584
    stamps = [start + i * 50_000_000 for i in range(80)]
    for camera in ("cam0", "cam1"):
        data = root / camera / "data"
        data.mkdir(parents=True)
        (data.parent / "sensor.yaml").symlink_to(demo / camera / "sensor.yaml")
        first = min((demo / camera / "data").glob("*.png"))
        with (data.parent / "data.csv").open("w") as stream:
            stream.write("#timestamp [ns],filename\n")
            for t in stamps:
                (data / f"{t}.png").symlink_to(first)
                stream.write(f"{t},{t}.png\n")
    imu = root / "imu0"
    imu.mkdir()
    (imu / "sensor.yaml").write_text(
        "T_BS: [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]\n"
        "gyroscope_noise_density: .002\naccelerometer_noise_density: .03\n"
        "gyroscope_random_walk: .00002\naccelerometer_random_walk: .003\n")
    with (imu / "data.csv").open("w") as stream:
        for i in range(801):
            if 724 <= i <= 733:
                continue
            stream.write(f"{start + i * 5_000_000},.01,-.02,.04,0,0,-9.81\n")
    # Use the same IMU-equipped input for both backends. A visual run must
    # still submit work to the original local BA scheduler.
    visual = root / "visual"
    subprocess.run([exe, "--euroc-dir", root, "--output", visual, "--no-gui",
                    "--config", configs / "visual.yaml", "--max-frames", "20"],
                   check=True)
    manifest = json.loads((visual / "run.json").read_text())
    assert not manifest["online_vislam"] and not manifest["inertial_ba"]
    assert manifest["local_ba_schedule"]["enabled"]
    assert manifest["local_ba_schedule"]["submitted"] > 0
    for name in ("vislam.csv", "imu_odometry.csv", "trajectory_imu.csv"):
        assert not (visual / name).exists()

    output = root / "result"
    subprocess.run([exe, "--euroc-dir", root, "--output", output, "--no-gui",
                    "--config", configs / "vislam.yaml", "--ba-window", "3",
                    "--imu-offset-s", ".001", "--fixed-imu-offset",
                    "--estimate-imu-extrinsics"], check=True)
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["online_vislam"] and manifest["online_preintegration"] == "tangent"
    assert not manifest["local_ba_schedule"]["enabled"]
    assert manifest["local_ba_schedule"]["submitted"] == 0
    states = rows(output / "vislam.csv")
    initial = next(s for s in states if s["status"] == "initialized")
    initial_frame = (int(initial["timestamp_ns"]) - start) // 50_000_000
    assert initial_frame < 20
    assert any(s["zupt"] == "1" for s in states)
    assert {s["status"] for s in states} == {
        "initializing", "initialized", "fused", "imu_gap"}
    fused = [s for s in states if s["status"] == "fused"]
    assert any(int(s["dropped_id"]) >= 0 for s in fused)
    for s in fused:
        members = s["frame_ids"].split()
        ids = [int(item[1:]) for item in members]
        assert len(ids) == int(s["states"]) and ids == sorted(set(ids))
        assert int(s["protected_id"]) == -1
        assert sum(m.startswith("K") for m in members) == int(s["keyframes"]) <= 3
        assert sum(m.startswith("F") for m in members) == int(s["ordinary"]) <= 3
        assert all(ids[-1] - int(m[1:]) < 6 for m in members if m.startswith("F"))
        assert int(s["expired_id"]) not in ids
        assert int(s["dropped_id"]) not in ids
        assert int(s["pixel_factors"]) >= 6
        assert int(s["prior_states"]) <= len(ids)
        if int(s["dropped_id"]) >= 0:
            assert int(s["prior_states"]) == len(ids)
    assert all(s["rotation_active"] == s["translation_active"] ==
               s["scale_active"] == "0" for s in states)
    assert all(s["offset_ns"] == "1000000" for s in states)
    assert any(s["has_prior"] == "1" for s in states)
    assert any(s["status"] == "imu_gap" and s["has_prior"] == "0" for s in states)
    odometry = rows(output / "imu_odometry.csv")
    times = [int(s["timestamp_ns"]) for s in odometry]
    assert times[:580] == [start + i * 5_000_000 for i in range(141, 721)]
    assert times == sorted(set(times))
    assert all((t - start) % 5_000_000 == 0 for t in times)
    assert all(not 724 <= (t - start) // 5_000_000 <= 733 for t in times)
    assert len(set(s["segment"] for s in odometry)) == 2
    poses = rows(output / "trajectory_imu.csv")
    assert len(poses) == len(stamps)
    for p in poses:
        assert math.sqrt(sum(float(p[k]) ** 2 for k in ("tx", "ty", "tz"))) < .01
        assert float(p["qx"]) ** 2 + float(p["qy"]) ** 2 < .0001

    # Exercise the independent all-frame solve on the continuous prefix.
    batch = root / "joint"
    subprocess.run([exe, "--euroc-dir", root, "--output", batch, "--no-gui",
                    "--image-mode", "rectified", "--max-frames", "70",
                    "--vislam", "--imu", "--imu-rounds", "1",
                    "--global-iterations", "4", "--imu-offset-s", ".001",
                    "--fixed-imu-offset"], check=True)
    solved = rows(batch / "inertial_states.csv")
    body = rows(batch / "trajectory_imu.csv")
    assert len(solved) == len(body) == 70
    for s, p in zip(solved, body):
        assert s["timestamp_ns"] == p["timestamp_ns"]
        assert [float(s[k]) for k in ("gx", "gy", "gz")] == [0., 0., 9.81]
        assert abs(float(s["bgz"]) - .04) < .001
        for axis in "xyz":
            assert abs(float(s["p" + axis]) - float(p["t" + axis])) < 1e-8
        dot = sum(float(s["q" + k]) * float(p["q" + k]) for k in "xyzw")
        assert abs(abs(dot) - 1) < 1e-8

    # Invalid settings and missing IMU input must not silently change backend.
    bad = root / "bad.yaml"
    command = [exe, "--euroc-dir", demo, "--output", root / "invalid",
               "--no-gui", "--max-frames", "2"]
    def reject(args, expected):
        result = subprocess.run(command + args, capture_output=True, text=True)
        assert result.returncode != 0 and expected in result.stderr, result.stderr

    reject(["--config", configs / "vislam.yaml"], "Missing raw IMU calibration")
    reject(["--config", configs / "visual.yaml", "--vislam"], "conflicts")
    reject(["--imu", "--config", configs / "visual.yaml"], "conflicts")
    reject(["--vislam-midpoint", "--config", configs / "vislam.yaml"], "Conflicting")
    for text, reason in [("use_imu: maybe", "use_imu"),
                         ("use_imu: true\nuse_imu: false", "duplicate"),
                         ("use_imu: true\npreintegration: unknown", "preintegration"),
                         ("preintegration: tangent", "use_imu")]:
        bad.write_text(text + "\n")
        reject(["--config", bad], reason)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        run(sys.argv[1], Path(sys.argv[2]).resolve(), Path(directory))
