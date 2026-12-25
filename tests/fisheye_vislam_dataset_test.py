"""Exercise causal native KB4 VI on TUM VI corridor4 and room1 without truth."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_mono_vio import body_csv


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def truncated_input(dataset, dest, count, cameras):
    # --max-frames alone leaves the full IMU buffer available to the solver.
    for sensor in (*cameras, "imu0"):
        (dest / sensor).mkdir(parents=True)
        (dest / sensor / "sensor.yaml").symlink_to((dataset / sensor / "sensor.yaml").resolve())
    last = set()
    for camera in cameras:
        images = dest / camera / "data"
        images.mkdir()
        remaining = count
        source = dataset / camera
        with (source / "data.csv").open() as src, (dest / camera / "data.csv").open("w") as out:
            for line in src:
                out.write(line)
                if line.startswith("#"):
                    continue
                stamp, filename = line.strip().split(",")
                (images / filename).symlink_to((source / "data" / filename).resolve())
                remaining -= 1
                if remaining == 0:
                    last.add(int(stamp))
                    break
        assert remaining == 0
    assert len(last) == 1
    end = last.pop()
    # Keep the first IMU sample at or after 'end' for interpolation.
    files = [Path(c) / "exposure.csv" for c in cameras if (dataset / c / "exposure.csv").exists()]
    for file in [*files, Path("imu0/data.csv")]:
        with (dataset / file).open() as src, (dest / file).open("w") as out:
            for line in src:
                out.write(line)
                if not line.startswith("#") and int(line.split(",")[0]) >= end:
                    break


def run(binary, dataset, root, slow_start, stereo):
    mav = root / "mav0"
    mav.mkdir()
    cameras = ("cam0", "cam1") if stereo else ("cam0",)
    for sensor in (*cameras, "imu0"):
        (mav / sensor).symlink_to((dataset / sensor).resolve(), target_is_directory=True)
    limit = 280 if stereo else (210 if slow_start else 155)
    short = root / "short/mav0"
    truncated_input(dataset, short, limit, cameras)
    profile = "vislam-accuracy-fisheye" + ("" if stereo else "-mono") + ".yaml"
    mode = ["--stereo-cycle", "--features", "250"] if stereo else ["--monocular", "--features", "320"]
    args = [binary, "--config", ROOT / "config" / profile, "--image-mode", "auto", *mode,
            "--cv-threads", "1", "--backend-threads", "1", "--no-gui", "--offline-imu",
            "--record-online-odometry", "--visual-sigma", "0.5",
            "--ba-window", "8", "--ba-iterations", "4", "--loop-features", "500",
            "--async-loop-keyframe-stride", "8", "--async-loop-max-queue-wait-ms", "0"]
    prefix, full = root / "prefix", root / "full"
    subprocess.run([*args, "--euroc-dir", short, "--output", prefix], check=True)
    subprocess.run([*args, "--euroc-dir", mav, "--max-frames", "345", "--output", full,
                    "--imu", "--imu-solver", "multiview", "--imu-rounds", "1",
                    "--global-iterations", "10"], check=True)
    assert not (prefix / "multiview.csv").exists()
    report = json.loads((full / "run.json").read_text())
    assert report["image_processing"] == "raw" and report["synchronized_replay_mapping"]
    assert report["mode"] == ("stereo" if stereo else "monocular")
    assert (report["stereo_baseline_m"] > 0.) == stereo
    assert report["gravity_aligned"] and report["online_preintegration"] == "tangent"
    assert report["multiview_odometry"] and report["inertial_solver"] == "multiview"
    history = rows(full / "metric_history.csv")
    assert history[0]["status"] == "optimized"
    if stereo:
        assert int(history[0]["frame"]) < 40 and not (full / "monocular_initialization.json").exists()
        second_frame = 0
    else:
        seed = json.loads((full / "monocular_initialization.json").read_text())
        assert seed["flow_seed"] and seed["verified_tracks"] >= 30 and seed["verified_history"] > 0
        second_frame = seed["second_frame"]
        if slow_start:
            assert 40 < second_frame <= 160 and seed["triangulated"] >= 65
            assert int(history[0]["frame"]) <= 180
        else:
            assert int(history[0]["frame"]) <= 120
    assert any(r["status"] == "conditional" for r in history)
    assert sum(r["status"] == "optimized" and int(r["supported"]) >= 10
               for r in history) >= 5
    assert report["multiview_gyro_rotation_sigma_rad"] == .002
    locked = [r for r in history if int(r["gyro_locked"])]
    if not slow_start:
        assert locked and history[-1] == locked[-1]
        if stereo:
            assert int(locked[0]["frame"]) < limit
        trials = [r for r in history if int(r["gyro_trial"])]
        assert len(trials) >= 3 and all(float(r["gyro_excitation_rad_s"]) >= .07 for r in trials)
        angles = np.array([[float(r["gyro_r" + a]) for a in "xyz"] for r in locked])
        assert np.all(angles == angles[0]) and 0. < np.linalg.norm(angles[0]) < .006
    stages = rows(full / "multiview.csv")
    assert stages[0]["stage"] == "metric" and stages[-1]["stage"] == "refinement"
    assert int(stages[-1]["aligned"]) > 0 and int(stages[-1]["linked"]) > 0
    assert all(float(r["initial_cost"]) >= float(r["final_cost"]) >= 0. for r in stages)
    nav = {int(r["timestamp_ns"]): r for r in rows(full / "inertial_states.csv")}
    stamps, poses = body_csv(full / "trajectory_imu.csv")
    assert len(nav) == 345 and len(stamps) >= 345 - second_frame
    for t, pose in zip(stamps, poses):
        state = nav[t]
        np.testing.assert_allclose([float(state["p" + a]) for a in "xyz"], pose[:3], atol=1e-8)
        assert [float(state["g" + a]) for a in "xyz"] == [0., 0., 9.81]

    # Neither the additional images nor the final solve may affect published poses.
    t, x = body_csv(prefix / "online_poses.csv", "odom_from_body_")
    s, y = body_csv(full / "online_poses.csv", "odom_from_body_")
    assert len(t) >= 30 and len(s) == len(t) + 345 - limit
    np.testing.assert_array_equal(t, s[:len(t)])
    np.testing.assert_allclose(x, y[:len(t)], rtol=0., atol=1.e-7)
    with (mav / "imu0/data.csv").open() as stream:
        packets = [int(row[0]) for row in csv.reader(stream)
                   if not row[0].startswith("#") and t[0] < int(row[0]) <= t[-1]]
    assert len(packets) > 8 * len(t)
    traces = []
    for run_dir in (prefix, full):
        data = [r for r in rows(run_dir / "imu_odometry.csv") if int(r["timestamp_ns"]) <= t[-1]]
        assert [int(r["timestamp_ns"]) for r in data] == packets
        assert all(r["segment"] == "1" and int(r["last_update_ns"]) <= int(r["timestamp_ns"])
                   for r in data)
        traces.append([[float(r[k]) for k in ("px", "py", "pz", "qx", "qy", "qz", "qw",
                                               "vx", "vy", "vz")] for r in data])
    np.testing.assert_allclose(*traces, rtol=0., atol=1.e-7)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        run(sys.argv[1], Path(sys.argv[2]), Path(temp),
            "--slow-start" in sys.argv[3:], "--stereo" in sys.argv[3:])
