"""Run the real MH_01 initializer with only cam0 and imu0 accessible."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_vislam import compare, sensor_times
import compare_mono_vio as body_eval
import evaluate_vi_covariance as covariance_eval


def check_timing(root):
    camera = np.arange(6, dtype=np.int64) * 50_000_000
    logs = root / "timing"
    logs.mkdir()
    (logs / "imu_odometry.csv").write_text(
        "timestamp_ns,segment,last_update_ns\n5000000,1,0\n155000000,2,150000000\n")
    cuts, diagnostics = body_eval.run_continuity(logs)
    assert diagnostics["segment_count"] == 2 and cuts == {150000000}
    parts = body_eval.comparison_segments(camera, np.array([0, 0, 0, 0, 0, 1]), cuts)
    np.testing.assert_array_equal(parts, [0, 0, 0, 1, 1, 2])
    truth = np.c_[np.arange(6), np.zeros((6, 2))]
    identity = np.tile(np.eye(3), (6, 1, 1))
    poses = np.c_[truth, np.tile([0., 0., 0., 1.], (6, 1))]
    short = body_eval.score(camera, poses, truth, identity, parts)
    assert short["pairs_0.1s"] == 1 and short["pairs_10s"] == 0
    long = body_eval.score(camera * 100, poses, truth, identity, parts)
    assert long["pairs_10s"] == 1 and long["rpe_10s_cm"] == 0
    # Nonzero right SE(3) perturbation. A raw translation difference would
    # fail both the frame rotation and the inverse left-Jacobian check.
    from scipy.linalg import expm
    base = expm(np.array([[0., 0., .6, .3], [0., 0., 0., -.4],
                         [-.6, 0., 0., .2], [0., 0., 0., 0.]]))
    delta = np.array([[0., -.4, .2, .1], [.4, 0., -.3, .5],
                      [-.2, .3, 0., -.5], [0., 0., 0., 0.]])
    target = base @ expm(delta)
    np.testing.assert_allclose(
        covariance_eval.right_error(base[:3, :3], base[:3, 3],
                                    target[:3, :3], target[:3, 3]),
        [.1, .5, -.5, .3, .2, .4], atol=1e-12)
    (logs / "feature.log").write_text("".join(
        f"whole feature tracker processing costs: {i}.0\n" for i in range(1, 6)))
    (logs / "estimator.log").write_text("".join(
        f"VINS_PROCESS {t + 100} 10.0\n" for t in camera[1::2]))
    (logs / "frontend_stages.csv").write_text(
        "frame,frontend_total_ms\n1,2\n2,7\n3,2\n4,7\n5,2\n")
    stats = body_eval.timing(camera, camera[1::2], [logs], logs)
    assert stats["vins_stage_sum_common"]["mean_ms"] == 13
    assert stats["vins_stage_sum_per_input"]["mean_ms"] == 9
    assert stats["tiger"]["timing"]["frontend_common"]["mean_ms"] == 2
    assert stats["tiger"]["timing"]["frontend_per_input"]["mean_ms"] == 4
    (logs / "feature.log").write_text("")
    try:
        body_eval.timing(camera, camera[1::2], [logs], logs)
    except ValueError as error:
        assert "complete VINS feature log" in str(error)
    else:
        raise AssertionError("Incomplete unstamped feature log accepted")


def check_body_comparison(root, output):
    # An independently subsampled TUM body trajectory, in a translated world.
    # An accidental camera lever arm or wxyz/xyzw swap must be detectable.
    stamps, _ = body_eval.body_csv(output / "online_poses.csv", "odom_from_body_")
    stamps = stamps[::2]
    mask, xyz, rotations = body_eval.euroc.read_truth(root, stamps, body=True)
    stamps = stamps[mask]
    quaternions = body_eval.euroc.rotation_from_matrix(rotations).as_quat()
    path = root / "truth_body.tum"
    data = np.column_stack((stamps * 1e-9, xyz + [1., -2., .5], quaternions))
    np.savetxt(path, data, fmt="%.9f")
    common = body_eval.compare(root, [output], [path])
    assert common["samples"] == len(stamps)
    assert "first_pose_sensor_s" not in common["metrics"]["output/final"]
    assert common["metrics"]["output/online"]["first_pose_sensor_s"] > 0
    assert common["continuity"]["output"]["segment_count"] == 1
    assert common["metrics"]["truth_body"]["native_period_ms"] > 99
    assert common["metrics"]["truth_body"]["long_intervals"] == 0
    assert common["metrics"]["truth_body"]["excess_gap_s"] == 0
    assert common["metrics"]["truth_body"]["exposure_fraction"] < .5
    assert common["metrics"]["truth_body"]["ate_cm"] < 1e-5
    assert common["metrics"]["truth_body"]["rpe_1s_deg"] < 1e-5
    assert common["metrics"]["output/online"]["ate_cm"] < 10
    # ORB tracking returns T_CW on the physical camera, while the final
    # EuRoC export already contains T_WB and uses nanosecond stamps.
    wb = np.tile(np.eye(4), (len(stamps), 1, 1))
    wb[:, :3, :3] = rotations
    wb[:, :3, 3] = xyz
    cw = np.linalg.inv(wb @ body_eval.euroc.read_calibration(root / "cam0/sensor.yaml"))
    track, final = root / "orb.txt", root / "orb_final.txt"
    np.savetxt(track, np.c_[stamps * 1e-9, cw[:, :3].reshape(-1, 12)])
    np.savetxt(final, np.c_[stamps, xyz, quaternions])
    orb = body_eval.compare(root, [output], [], orb_online=track, orb_trajectory=final)
    for key in ("ORB-SLAM3/online", "ORB-SLAM3/final"):
        assert orb["metrics"][key]["ate_cm"] < 1e-5
    # Project translation in the initial body axes. A length error on a
    # straight trajectory must not acquire a transverse component.
    truth = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    poses = np.column_stack((1.2 * truth, np.tile([0., 0., 0., 1.], (3, 1))))
    straight = body_eval.score(np.arange(3) * 10**9, poses, truth,
                               np.tile(np.eye(3), (3, 1, 1)), np.zeros(3))
    assert straight["moving_pairs_1s"] == 2
    assert straight["ate_cm"] > 10
    assert np.isclose(straight["diagnostic_scale_to_truth"], 1 / 1.2)
    assert straight["diagnostic_sim3_ate_cm"] < 1e-8
    assert np.isclose(straight["along_1s_cm"], 20.)
    assert np.isclose(straight["across_1s_cm"], 0.)
    assert straight["pairs_2s"] == straight["moving_pairs_2s"] == 1
    assert np.isclose(straight["rpe_2s_cm"], 40.)
    assert np.isclose(straight["rpe_2s_deg"], 0.)
    assert np.isclose(straight["along_2s_cm"], 40.)
    assert np.isclose(straight["across_2s_cm"], 0.)
    split = body_eval.score(np.arange(3) * 10**9, poses, truth,
                            np.tile(np.eye(3), (3, 1, 1)), np.array([0, 0, 1]))
    assert split["pairs_1s"] == 1 and split["pairs_2s"] == 0
    assert "rpe_2s_cm" not in split
    data[:, 1:4] *= 1.5
    np.savetxt(path, data, fmt="%.9f")
    assert body_eval.compare(root, [output], [path])["metrics"]["truth_body"]["ate_cm"] > 1
    for offset in (0., .003):
        data[1, 0] = data[0, 0] + offset
        np.savetxt(path, data, fmt="%.9f")
        with np.testing.assert_raises(ValueError):
            body_eval.compare(root, [output], [path])


def check_occlusion(args, dataset, root):
    # Keep just cam0 and imu0. Six blind exposures on a turn should cost
    # no ordinary-frame slots or duplicate preintegrations.
    sequence = root / "occlusion"
    cam = sequence / "cam0"
    (cam / "data").mkdir(parents=True)
    (sequence / "imu0").symlink_to((dataset / "imu0").resolve(), target_is_directory=True)
    (cam / "sensor.yaml").symlink_to((dataset / "cam0/sensor.yaml").resolve())
    blank = sequence / "black.pgm"
    blank.write_bytes(b"P5\n752 480\n255\n" + bytes(752 * 480))
    with (dataset / "cam0/data.csv").open() as stream:
        rows = list(csv.reader(stream))[:386]
    with (cam / "data.csv").open("w") as stream:
        csv.writer(stream).writerows(rows)
    for index, (_, filename) in enumerate(rows[1:]):
        source = blank if 305 <= index < 311 else dataset / "cam0/data" / filename
        (cam / "data" / filename).symlink_to(source.resolve())
    output = root / "recovery"
    command = args.copy()
    command[command.index("--euroc-dir") + 1] = sequence
    command[command.index("--output") + 1] = output
    subprocess.run([*command, "--max-frames", "385", "--backend-threads", "1",
                    "--vi-relative-covariance"], check=True)
    with (output / "vislam.csv").open() as stream:
        states = {row["timestamp_ns"]: row for row in csv.DictReader(stream)}
    blind = [states[rows[i + 1][0]] for i in range(305, 311)]
    assert all(s["status"] == "imu_bridge" and s["pose_prior"] == "0" and
               s["recovery_pending"] == "1" for s in blind)
    assert len({s["frame_ids"] for s in blind}) == 1
    first = states[rows[312][0]]
    assert first["status"] == "fused" and first["latest_only"] == "0"
    assert first["pose_prior"] == "1" and int(first["tracking_anchors"]) >= 8
    assert int(first["fixed_pixels"]) > 0 and first["has_prior"] == "1"
    assert first["recovery_pending"] == "1"
    assert not any(s["status"] == "visual_rejected" for s in states.values())
    with (output / "vi_relative_covariance.csv").open() as stream:
        reports = list(csv.DictReader(stream))
    assert {r["to_ns"] for r in reports} == {
        t for t, s in states.items() if s["status"] == "fused" and s["latest_only"] == "0"}
    recovered = next(r for r in reports if r["to_ns"] == rows[312][0])
    assert recovered["from_ns"] == rows[305][0] and recovered["valid"] == "1"
    p = np.array([[float(recovered[f"p{min(i,j)}{max(i,j)}"]) for j in range(6)]
                  for i in range(6)])
    assert np.min(np.linalg.eigvalsh(p)) > 0
    assert np.isclose(np.sqrt(np.trace(p[:3, :3])), float(recovered["translation_rms_m"]))
    summary = covariance_eval.evaluate(dataset, output)
    assert summary["reports"] == len(reports)
    assert any(r["from_id"] == 304 and r["to_id"] == 311 for r in summary["long_intervals"])
    assert sum(v["joint"]["pairs"] for v in summary["segments"].values()) > 10


def run(exe, dataset, root):
    for name in ("cam0", "imu0"):
        (root / name).symlink_to((dataset / name).resolve(), target_is_directory=True)
    output = root / "output"
    count = 385
    args = [exe, "--euroc-dir", root, "--monocular", "--config",
            ROOT / "config/vislam-mono.yaml", "--no-gui", "--offline-imu",
            "--record-online-odometry", "--profile-frontend",
            "--ba-window", "8", "--ba-iterations", "4", "--output", output]
    subprocess.run([*args, "--max-frames", str(count)], check=True)
    assert not (output / "vi_relative_covariance.csv").exists()
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["mode"] == "monocular" and manifest["stereo_baseline_m"] == 0
    assert not manifest["mono_fast_init"]
    assert manifest["gravity_aligned"] and manifest["metric_scale"]
    assert manifest["factor_kind"] == "monocular_left"
    assert all(manifest[k] == 1 for k in ("gyro_noise_scale", "accel_noise_scale",
                                         "gyro_walk_scale", "accel_walk_scale"))
    quality = json.loads((output / "landmark_quality.json").read_text())
    assert quality["factor_kind"] == manifest["factor_kind"]
    assert quality["source_counts"]["monocular_temporal"] > 0
    assert manifest["async_loop_closure"] and manifest["loop_model"] == "4dof"
    assert manifest["metric_loop_accepted"] == 0
    with (output / "vislam.csv").open() as stream:
        states = list(csv.DictReader(stream))
    seed = next(r for r in states if r["status"] == "initialized")
    assert seed["scale_active"] == "1" and float(seed["metric_scale"]) > 0
    assert all(s["status"] == "initializing" for s in states[:states.index(seed)])
    assert any(r["has_prior"] == "1" and int(r["pixel_factors"]) for r in states)
    assert {r["latest_only"] for r in states if r["status"] == "fused"} == {"0", "1"}
    assert all(r["catch_up"] == "0" for r in states)
    # The visual map changes units, the physical IMU-camera baseline never does.
    def positions(filename, columns):
        with (output / filename).open() as stream:
            return {row["timestamp_ns"]: np.array([float(row[k]) for k in columns])
                    for row in csv.DictReader(stream)}

    baseline = np.linalg.norm([float(seed["tbc_" + axis]) for axis in "xyz"])
    for camera, body, prefix in (("online_odometry.csv", "online_poses.csv", "odom_from_body_"),
                                 ("trajectory.csv", "trajectory_imu.csv", "")):
        centres = positions(camera, ("tx", "ty", "tz"))
        origins = positions(body, [prefix + "t" + axis for axis in "xyz"])
        assert centres.keys() == origins.keys()
        assert np.allclose([np.linalg.norm(centres[t] - origins[t]) for t in centres],
                           baseline, atol=1e-6)
    # Full VI BA can use inertial states during bootstrap, but may never
    # publish the placeholder images as visual estimates or rewrite odometry.
    batch = root / "batch"
    command = args.copy()
    command[command.index("--output") + 1] = batch
    subprocess.run([*command, "--max-frames", str(count), "--imu", "--imu-rounds", "1",
                    "--imu-solver", "staged", "--global-iterations", "4"], check=True)
    assert json.loads((batch / "run.json").read_text())["inertial_ba"]
    with (batch / "coarse/inertial_states.csv").open() as stream:
        sparse = list(csv.DictReader(stream))
    assert 2 < len(sparse) < count
    assert (batch / "online_poses.csv").read_bytes() == (output / "online_poses.csv").read_bytes()
    with (batch / "inertial_states.csv").open() as stream:
        nav = {int(row["timestamp_ns"]): row for row in csv.DictReader(stream)}
    times, body = body_eval.body_csv(batch / "trajectory_imu.csv")
    assert len(nav) == count and len(times) < count
    assert np.array_equal(times, body_eval.body_csv(output / "trajectory_imu.csv")[0])
    for t, pose in zip(times, body):
        state = nav[t]
        np.testing.assert_allclose([float(state["p" + k]) for k in "xyz"], pose[:3], atol=1e-8)
        assert [float(state["g" + k]) for k in "xyz"] == [0., 0., 9.81]
    check_occlusion(args, dataset, root)
    # Both runs bootstrap without access to cam1 or to ground truth.
    fast = root / "early"
    fast_args = [*args, "--backend-threads", "1"]
    fast_args[fast_args.index("--config") + 1] = ROOT / "config/vislam-accuracy-mono.yaml"
    fast_args[fast_args.index("--output") + 1] = fast
    subprocess.run([*fast_args, "--max-frames", str(count), "--imu",
                    "--imu-solver", "multiview", "--imu-rounds", "1",
                    "--global-iterations", "5"], check=True)
    with (fast / "multiview.csv").open() as stream:
        passes = list(csv.DictReader(stream))
    assert [p["stage"] for p in passes] == [
        "metric", "links", "alignment", "projection", "refinement"]
    assert all(2 < int(p["states"]) < count and int(p["pixels"]) > 0 and
               float(p["initial_cost"]) >= float(p["final_cost"]) >= 0 for p in passes)
    assert int(passes[-1]["revisit_support"]) < 3
    assert int(passes[-1]["aligned"]) > 0
    assert 0 < int(passes[-1]["refound"]) <= int(passes[-1]["searches"])
    with (fast / "inertial_states.csv").open() as stream:
        nav = {int(row["timestamp_ns"]): row for row in csv.DictReader(stream)}
    stamps, poses = body_eval.body_csv(fast / "trajectory_imu.csv")
    assert len(nav) == count and len(stamps) < count
    for stamp, pose in zip(stamps, poses):
        state = nav[stamp]
        np.testing.assert_allclose([float(state["p" + k]) for k in "xyz"],
                                   pose[:3], atol=1e-8)
        assert [float(state["g" + k]) for k in "xyz"] == [0., 0., 9.81]
    report = json.loads((fast / "monocular_initialization.json").read_text())
    assert report["flow_seed"] and 0 < report["verified_history"] <= 16
    live_report = json.loads((fast / "run.json").read_text())
    assert live_report["mono_fast_init"] and live_report["multiview_odometry"]
    assert live_report["multiview_history_noise"]["accel_walk"] == 1.
    assert live_report["multiview_weak_history_noise"]["accel_walk"] == .25
    assert live_report["multiview_weak_history_noise"]["accel"] == 3.
    assert not (output / "metric_history.csv").exists()
    assert not (output / "mono_alignment.csv").exists()
    with (fast / "mono_alignment.csv").open() as stream:
        trials = list(csv.DictReader(stream))
    assert len(trials) >= 2 and trials[-1]["consistent"] == "1"
    for trial in trials[-2:]:
        assert trial["scale_observable"] == "1"
        assert float(trial["excitation_m"]) > float(trial["required_m"]) >= .04
        assert 0 <= float(trial["residual_m"]) < .04
    assert all(t["consistent"] == "0" for t in trials[:-1])
    with (fast / "metric_history.csv").open() as stream:
        history = list(csv.DictReader(stream))
    assert all(int(r["weak_start"]) == 0 for r in history)
    assert all(int(r["states"]) <= int(r["capacity"]) <= 64 for r in history)
    assert {(int(r["capacity"]), int(r["boundary"])) for r in history} == {(56, 3)}
    # The published state changes origin only gradually relative to the
    # integrated prediction. No bound is placed on actual camera motion.
    innovation = np.array([float(r["innovation_m"]) for r in history])
    correction = np.array([float(r["correction_m"]) for r in history])
    assert np.all((correction >= 0.) & (correction <= .0092001))
    assert np.all(correction <= innovation + 1.e-10)
    assert np.any(correction > 0.)
    optimized = [r for r in history if r["status"] == "optimized"]
    assert len(optimized) >= 5 and any(r["status"] == "conditional" for r in history)
    assert all(int(r["supported"]) >= 10 and int(r["pixels"]) > 0 for r in optimized)
    # Repeat a shorter prefix without the terminal pass. Nothing that
    # arrives after these camera/IMU samples may alter the published body.
    prefix = root / "prefix"
    shorter = fast_args.copy()
    shorter[shorter.index("--output") + 1] = prefix
    subprocess.run([*shorter, "--max-frames", "145"], check=True)
    assert not (prefix / "multiview.csv").exists()
    assert not (prefix / "multiview_gyro.csv").exists()
    with (fast / "multiview_gyro.csv").open() as stream:
        gyro = list(csv.DictReader(stream))
    assert len(gyro) == 1
    fit = gyro[0]
    matrix = np.array([float(fit[f"m{i}{j}"]) for i in range(3) for j in range(3)])
    delta = abs(matrix - np.eye(3).ravel())
    if fit["active"] == "1":
        assert float(fit["excitation_rad_s"]) >= .03
        assert delta.max() <= 3 * float(fit["prior_sigma"]) + 1.e-12
    else:
        assert delta.max() == 0
    early_t, early_pose = body_eval.body_csv(prefix / "online_poses.csv", "odom_from_body_")
    full_t, full_pose = body_eval.body_csv(fast / "online_poses.csv", "odom_from_body_")
    assert len(early_t) >= 25
    np.testing.assert_array_equal(early_t, full_t[:len(early_t)])
    np.testing.assert_allclose(early_pose, full_pose[:len(early_t)], atol=1.e-7, rtol=0.)
    def imu_prefix(run):
        with (run / "imu_odometry.csv").open() as stream:
            return np.array([[float(r[k]) for k in ("px", "py", "pz", "qx", "qy", "qz", "qw")]
                             for r in csv.DictReader(stream)
                             if int(r["timestamp_ns"]) <= early_t[-1]])
    packets = imu_prefix(prefix)
    assert len(packets) > 8 * len(early_t)
    np.testing.assert_allclose(packets, imu_prefix(fast), atol=1.e-7, rtol=0.)
    with (fast / "online_poses.csv").open() as stream:
        start = next(csv.DictReader(stream))
    assert int(start["timestamp_ns"]) < int(seed["timestamp_ns"])
    assert int(start["frame"]) >= report["second_frame"] - report["verified_history"] + 45
    with (fast / "vislam.csv").open() as stream:
        initialized = next(s for s in csv.DictReader(stream) if s["status"] == "initialized")
        assert initialized["timestamp_ns"] == start["timestamp_ns"]
    # The estimator has completed before ground truth becomes visible.
    name = "state_groundtruth_estimate0"
    (root / name).symlink_to((dataset / name).resolve(), target_is_directory=True)
    check_body_comparison(root, output)
    early_metrics = compare(root, fast, False, count, True)
    assert early_metrics["cam0_coverage"] and early_metrics["ate_cm"] < 10
    assert early_metrics["inertial"]["segments"] == 1
    live = early_metrics["inertial"]["common_body"]
    assert live["paired_samples"] >= live["vi_samples"] - 2
    assert max(live[k] for k in ("vi_ate_cm", "imu_ate_cm")) < 5
    early_final = compare(root, fast, False, count, False)
    assert early_final["cam0_coverage"]
    assert early_final["output_frames"] == count - report["second_frame"] + 1 + report["verified_history"]
    for online in (True, False):
        result = compare(root, output, False, count, online)
        assert result["cam0_coverage"] and result["ate_cm"] < 10, result
        assert abs(result["diagnostic_scale_to_truth"] - 1.) < .1
        assert result["inertial"]["imu_samples"] > 500
        odom = result["inertial"]["odometry"]
        assert 0 < odom["pairs_2s"] < odom["pairs_1s"]
        assert np.isfinite(odom["translation_rpe_2s_cm"])
        assert np.isfinite(odom["rotation_rpe_2s_deg"])
        assert result["inertial"]["segments"] == 1 and not result["inertial"]["packet_gaps"]
        assert result["inertial"]["final_scale"] > 0
        if online:
            assert result["output_frames"] == count - result["metric_start_frame"]
            stamps = sensor_times(root, "cam0")
            assert stamps[result["metric_start_frame"]] == int(seed["timestamp_ns"])
            assert np.isfinite(result["inertial"]["scale"])
    # With insufficient post-bootstrap history no metric pose may leak out.
    second = json.loads((output / "monocular_initialization.json").read_text())["second_frame"]
    early = subprocess.run([*args, "--max-frames", str(second + 25)],
                           capture_output=True, text=True)
    assert early.returncode and "observable metric scale" in early.stderr, early.stderr
    assert not (output / "trajectory.csv").exists()
    for file in ("online_odometry.csv", "imu_odometry.csv"):
        with (output / file).open() as stream:
            assert not list(csv.DictReader(stream))
    assert not json.loads((output / "run.json").read_text())["completed"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        check_timing(Path(temp))
        run(sys.argv[1], Path(sys.argv[2]), Path(temp))
