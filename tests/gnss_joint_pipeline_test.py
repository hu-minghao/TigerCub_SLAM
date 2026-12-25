"""Exercise the actual image / VI / antenna path on the bundled moving rig.

Both IMU and GNSS inputs are synthesized from the demo reference. This checks
state and coordinate plumbing, not accuracy against an independent reference.
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation


def simulate(demo, root):
    # Give the 6 s demo enough varying speed to initialize monocular scale
    # before its last turn. Retiming is common to images, IMU and antenna.
    with (demo / "state_groundtruth_estimate0/data.csv").open() as stream:
        data = list(csv.reader(stream))[1:]
    stamps = np.array([int(row[0]) for row in data], dtype=np.int64)
    start = stamps[0]

    def retime(t):
        return t + np.rint(120_000_000 * np.sin(np.pi * (t - start) * 1e-9)).astype(np.int64)

    for camera in ("cam0", "cam1"):
        cam = root / camera
        cam.mkdir()
        for name in ("sensor.yaml", "data"):
            (cam / name).symlink_to(demo / camera / name)
        with (demo / camera / "data.csv").open() as source, (cam / "data.csv").open("w") as dest:
            dest.write(next(source))
            for t, name in csv.reader(source):
                dest.write(f"{retime(int(t))},{name}\n")
    factor = 1. + .12 * np.pi * np.cos(np.pi * (stamps - start) * 1e-9)
    stamps = retime(stamps)
    seconds = (stamps - stamps[0]) * 1e-9
    states = np.array([row[1:11] for row in data], dtype=float)
    states[:, 7:10] /= factor[:, None]
    orientation = Rotation.from_quat(states[:, [4, 5, 6, 3]])
    rates = (orientation[:-1].inv() * orientation[1:]).as_rotvec() / np.diff(seconds)[:, None]
    omega = np.vstack((rates[0], .5 * (rates[1:] + rates[:-1]), rates[-1]))
    accel = np.gradient(states[:, 7:10], seconds, axis=0) + [0., 0., 9.81]
    specific_force = orientation.inv().apply(accel)
    imu = root / "imu0"
    imu.mkdir()
    (imu / "sensor.yaml").write_text(
        "T_BS: [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]\n"
        "gyroscope_noise_density: .002\naccelerometer_noise_density: .03\n"
        "gyroscope_random_walk: .00002\naccelerometer_random_walk: .003\n")
    with (imu / "data.csv").open("w", newline="") as stream:
        csv.writer(stream).writerows((t, *w, *a) for t, w, a in zip(stamps, omega, specific_force))

    gnss = root / "gnss0"
    gnss.mkdir()
    (gnss / "sensor.yaml").write_text(
        "mode: fix\nsource: synthetic_test\ntime_offset_s: -0.015\n"
        "body_to_antenna_m: [0.14, -0.05, 0.23]\nlever_arm_prior_sigma_m: 0.5\n"
        "min_baseline_m: 0.4\n")
    # A few metres about the equator. Use its meridional and transverse
    # radii separately. Input times lie between adjacent camera exposures.
    antenna = states[:, :3] + orientation.apply([.35, -.24, .31])
    with (gnss / "data.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("timestamp_ns,latitude_deg,longitude_deg,height_m,"
                        "sigma_e_m,sigma_n_m,sigma_u_m,status".split(","))
        for i in range(6, len(stamps), 20):
            east, north, up = antenna[i] - antenna[0]
            writer.writerow([stamps[i] + 15_000_000, np.degrees(north / 6335439.327),
                             np.degrees(east / 6378137.), up, .04, .04, .06, 0])


    raw_receiver(root / "raw", stamps, seconds, antenna)


def raw_receiver(root, stamps, seconds, antenna):
    """Four navigation systems, independent code offsets and one oscillator."""
    root.mkdir()
    settings = (root.parent / "gnss0/sensor.yaml").read_text()
    (root / "sensor.yaml").write_text(settings.replace("mode: fix", "mode: raw"))
    # At latitude = longitude = 0 the ECEF axes are Up, East, North.
    origin = np.array([6378137., 0., 0.])
    positions = origin + (antenna - antenna[0])[:, [2, 0, 1]]
    velocity = np.gradient(positions, seconds, axis=0)
    light, earth, carrier = 299792458., 7.2921151467e-5, 1575420000.
    clocks = dict(G=65000., R=66500., E=69000., C=67000.)

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    with (root / "data.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("timestamp_ns,satellite,sx_m,sy_m,sz_m,svx_mps,svy_mps,svz_mps,"
                        "sat_clock_s,sat_drift_sps,pseudorange_m,doppler_hz,carrier_hz,"
                        "sigma_range_m,sigma_rate_mps,code_delay_m,cn0_dbhz".split(","))
        for i in range(6, len(stamps), 20):
            t, p, v = seconds[i], positions[i], velocity[i]
            for j, system in enumerate("GRECERCGRCEG"):
                az, el = j * np.pi / 6, .25 + .32 * (j % 4)
                ray = np.array([np.sin(el), np.cos(el) * np.cos(az), np.cos(el) * np.sin(az)])
                sv = np.array([1450. - 25 * j, -500., 1450. + 130 * j])
                sat = origin + (21000000. + 12530 * j) * ray + t * sv
                distance = np.linalg.norm(sat - p)
                code = (distance + earth/light * cross(sat, p) - light * 1.e-5 + 7.
                        + clocks[system] + 1.2 * t + (light * .001 if t >= 4.5 else 0.))
                rate = ((sv - v) @ (sat - p) / distance + 1.2
                        + earth/light * (cross(sv, p) + cross(sat, v)))
                writer.writerow([stamps[i] + 15_000_000, f"{system}{j+1:02}", *sat, *sv,
                                 1.e-5, 0., code, -rate * carrier / light, carrier, .3, .08, 7., 45.])


def run(binary, root, camera, raw=False):
    out = root / (camera + ("-raw" if raw else ""))
    (root / "vi.yaml").write_text(
        "use_imu: true\npreintegration: tangent\n"
        "vislam_window_hz: 10\nrecent_full_states: 6\nhistorical_ba: false\n"
        "deterministic_vi_replay: true\nestimate_time_offset: false\n" +
        ("mono_fast_init: true\n" if camera == "mono" else ""))
    args = [binary, "--euroc-dir", root, "--no-gui", "--offline-imu",
            "--config", root / "vi.yaml", "--loop-model", "off", "--output", out,
            "--cv-threads", "1", "--backend-threads", "1", "--ba-window", "7",
            "--ba-iterations", "4", "--record-online-odometry",
            "--monocular" if camera == "mono" else "--stereo-cycle",
            "--gvins", "--gnss-joint", "--estimate-gnss-extrinsic"]
    if raw:
        args.extend(["--gnss-dir", root / "raw", "--calibrate-camera-imu"])
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run(args, env=env, check=True)
    summary = json.loads((out / "gnss_summary.json").read_text())
    assert summary["aligned"] and summary["estimate_lever_arm"], summary
    assert summary["joint_viba"] and summary["joint_updates"] >= 3, summary
    assert summary["time_offset_ns"] == -15_000_000
    assert summary["initial_body_to_antenna_m"] == [.14, -.05, .23]
    assert summary["lever_arm_observable_rank"] > 0, summary
    initial = np.array(summary["initial_body_to_antenna_m"])
    with (out / "gnss_joint.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == summary["joint_trials"]
    assert all(None not in row and None not in row.values() for row in rows)
    accepted = [row for row in rows if row["accepted"] == "1"]
    assert len(accepted) == summary["joint_updates"]
    with (out / "vislam.csv").open() as stream:
        windows = {r["timestamp_ns"]: r for r in csv.DictReader(stream)}
    if camera == "mono":
        scales = [float(r["metric_scale"]) for r in windows.values()
                  if r["status"] in ("initialized", "fused")]
        assert scales and min(scales) == max(scales) == 1., scales[:3]
    assert any(int(r["gnss_retired"]) > 0 for r in windows.values())
    for row in accepted:
        state = windows[row["timestamp_ns"]]
        assert state["status"] == "fused" and int(state["gnss_added"]) > 0
        assert int(row["last_gnss_ns"]) < int(row["timestamp_ns"])
        for key in ("bgx", "bgy", "bgz", "bax", "bay", "baz"):
            assert abs(float(state[key]) - float(row[key])) < 1e-10
    assert any(row["incoming_prior"] == "1" for row in accepted)
    if raw:
        assert summary["mode"] == "raw"
        assert any(int(r["calibration_dims"]) == 7 for r in windows.values())
        assert all(int(row["satellites"]) > 0 for row in accepted)
        # The common 1 ms jump must survive the old clock leaving the window.
        assert float(accepted[-1]["gps_clock_m"]) > 360000.
        for row in accepted:
            gps = float(row["gps_clock_m"])
            for key, delta in (("glo", 1500.), ("gal", 4000.), ("bds", 2000.)):
                assert abs(float(row[key + "_clock_m"]) - gps - delta) < 2.
            assert abs(float(row["clock_drift_mps"]) - 1.2) < .5
    arms = np.array([[float(row[f"lever_arm_{axis}_m"]) for axis in "xyz"] for row in accepted])
    changes = np.linalg.norm(arms - initial, axis=1)
    assert .001 < max(changes) <= 3. * summary["lever_arm_prior_sigma_m"], summary
    for row in accepted:
        assert row["status"] == "accepted"
        assert int(row["epochs"]) >= (1 if row["incoming_prior"] == "1" else 3)
        if row["epochs"] == "1":
            assert row["yaw_active"] == "0"
        assert int(row["last_gnss_ns"]) <= int(row["timestamp_ns"])
        assert int(row["pixels"]) >= 6 and int(row["points"]) > 0
        assert np.isfinite([float(x) for key, x in row.items() if key != "status"]).all()
    with (out / "global_poses.csv").open() as stream:
        poses = list(csv.DictReader(stream))
    assert len(poses) == summary["poses"]
    assert all(int(row["last_gnss_ns"]) <= int(row["timestamp_ns"]) for row in poses)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        simulate(Path(sys.argv[2]).resolve(), path)
        for model in ("stereo", "mono"):
            run(Path(sys.argv[1]).resolve(), path, model)
        run(Path(sys.argv[1]).resolve(), path, "stereo", raw=True)
        script = Path(__file__).resolve().parents[1] / "scripts/gnss_calibration_report.py"
        report = json.loads(subprocess.check_output(
            [sys.executable, script, path / "stereo", path / "mono"]))
        assert len(report) == 2
        for run in report:
            assert sum(run["rank_counts"].values()) == run["updates"]
            assert run["joint_status"]["accepted"] >= 3
            assert run["graph_final_m"] != run["initial_m"]
