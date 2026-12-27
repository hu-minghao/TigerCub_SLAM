"""Synthetic stationary rig with a 1 ms clock shift, then an IMU gap."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_vislam import (accuracy_checks, body_errors, bridge_errors, common_body_errors,
                             handoff_summary, imu_vi_separation, replay_summary,
                             segment_transitions)


def test_segment_transitions():
    stamps = np.array([0, 5, 10, 15, 60]) * 1_000_000
    velocity = np.tile([2., 0., 0.], (5, 1))
    xyz = stamps[:, None] * 1e-9 * velocity
    xyz[3:, 1] += .16
    transitions = segment_transitions(stamps, [1, 1, 2, 3, 4], xyz,
                                      np.tile(np.eye(3), (5, 1, 1)), velocity)
    assert len(transitions) == 3
    assert np.isclose(transitions[0]["step_cm"], 1.)
    assert np.isclose(transitions[0]["motion_residual_cm"], 0.)
    assert np.isclose(transitions[1]["motion_residual_cm"], 16.)
    assert "motion_residual_cm" not in transitions[2]


def test_accuracy_checks():
    visual = dict(ate_cm=1., run_completed=True, stereo_coverage=True)
    vi = dict(visual, inertial=dict(segments=1, packet_gaps=0,
                                   common_body=dict(imu_minus_vi_cm=0.)))
    assert all(accuracy_checks(visual, vi).values())
    vi["inertial"]["common_body"]["imu_minus_vi_cm"] = .00001
    assert not accuracy_checks(visual, vi)["imu_ate_le_vi_same_times"]
    vi["inertial"]["packet_gaps"] = 1
    assert not accuracy_checks(visual, vi)["continuous_imu"]
    vi["ate_cm"] = 1.0001
    assert not accuracy_checks(visual, vi)["vi_ate_le_visual"]


def test_common_clock():
    # Exact packet, interpolated packet, a gap, a restart and an endpoint.
    stamps = np.array([0, 5, 10, 30, 35, 40], dtype=np.int64) * 1_000_000
    segments = np.array([1, 1, 1, 1, 2, 2])
    xyz = np.column_stack((stamps * 1e-9, np.zeros((6, 2))))
    poses, states = [], []
    for ms in (0, 7, 10, 18, 32, 40, 45):
        t = ms * 1_000_000 - 100_000
        poses.append(dict(timestamp_ns=t, odom_from_body_tx=ms * .001,
                          odom_from_body_ty=0, odom_from_body_tz=0))
        states.append(dict(timestamp_ns=t, status="fused", offset_ns=100_000))

    def reference(dataset, times, body):
        assert body and list(times) == [0, 7_000_000, 10_000_000, 40_000_000]
        values = np.column_stack((times * 1e-9, np.zeros((4, 2))))
        return np.ones(4, dtype=bool), values, None

    with patch("evaluate_euroc.read_truth", reference):
        split = common_body_errors(None, poses, states, stamps, xyz, segments)
        assert split["paired_samples"] == 4 and "imu_ate_cm" not in split
        left, right = split["by_segment"]
        assert left["truth_samples"] == 3 and left["vi_ate_cm"] < 1e-10
        assert right["truth_samples"] == 1 and "vi_ate_cm" not in right
        states[4]["status"] = "visual_rejected"
        single = common_body_errors(None, poses, states, stamps, xyz, segments * 0)
        assert single["vi_samples"] == 6 and single["paired_samples"] == 4
        assert single["imu_ate_cm"] < 1e-10 and single["vi_ate_cm"] < 1e-10


def test_body_errors_after_reset():
    stamps = np.arange(6, dtype=np.int64) * 1_000_000_000
    xyz = np.column_stack((np.arange(6.), np.zeros((6, 2))))
    rotations = np.tile(np.eye(3), (6, 1, 1))
    mask = np.arange(6) < 4
    with patch("evaluate_euroc.read_truth", return_value=(mask, xyz[mask], rotations[mask])), \
            patch("evaluate_euroc.reference_segments", return_value=np.zeros(4, dtype=int)):
        late = body_errors(None, stamps, xyz, rotations, np.array([1, 1, 1, 1, 2, 2]))
        assert "ate_cm" not in late and late["truth_segment"] == 1
        assert late["truth_segment_ate_cm"] < 1e-9
        split = body_errors(None, stamps, xyz, rotations, np.array([1, 1, 2, 2, 2, 2]))
        assert "ate_cm" not in split and "truth_segment_ate_cm" not in split
        assert "translation_rpe_2s_cm" not in split


def test_imu_vi_separation():
    # Visual motion along +Y corresponds to IMU motion along +X in another
    # odometry frame. The 2 ms clock offset applies to every camera sample.
    tick = 1_000_000
    poses, states = [], []
    for frame in range(17):
        t = (50 * frame - 2) * tick
        poses.append(dict(timestamp_ns=t, frame=frame, odom_from_body_tx=3.,
                          odom_from_body_ty=frame * .05, odom_from_body_tz=0.,
                          odom_from_body_qx=0., odom_from_body_qy=0.,
                          odom_from_body_qz=2**-.5, odom_from_body_qw=2**-.5))
        states.append(dict(timestamp_ns=t, status="fused", offset_ns=2 * tick))
    states[2]["status"] = "visual_rejected"
    stamps = np.arange(5, 801, 5) * tick
    xyz = np.column_stack([stamps * 1e-9, np.zeros((len(stamps), 2))])
    xyz[stamps == 525 * tick, 1] = .75  # spike missed at 20 Hz
    xyz[stamps == 100 * tick, 1] = 9.   # rejected visual reference
    restart = stamps > 700 * tick
    xyz[restart, 0] += 10.
    summary = imu_vi_separation(poses, states, stamps, xyz,
                                np.tile(np.eye(3), (len(stamps), 1, 1)),
                                restart.astype(int) + 1, restart * 700 * tick)
    assert summary["peak_timestamp_ns"] == 525 * tick and summary["peak_frame"] == 11
    assert np.isclose(summary["age_gt_500_ms"]["max_cm"], 75.)
    assert summary["age_le_500_ms"]["max_cm"] < 1e-9
    assert summary["skipped_packets"] == 19 + 10


def rows(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def check_visual_outage(exe, source, stamps):
    # Two complete camera blackouts on the stationary rig. Keep all physical
    # IMU packets, including those between the last good and recovered images.
    data = source / "outage"
    data.mkdir()
    (data / "imu0").symlink_to(source / "imu0")
    blank = data / "black.pgm"
    blank.write_bytes(b"P5\n752 480\n255\n" + bytes(752 * 480))
    for camera in ("cam0", "cam1"):
        c = data / camera
        (c / "data").mkdir(parents=True)
        for name in ("sensor.yaml", "data.csv"):
            (c / name).symlink_to(source / camera / name)
        for i, t in enumerate(stamps):
            path = c / "data" / f"{t}.png"
            missing = 30 <= i < 36 or 50 <= i < 65
            path.symlink_to(blank if missing else source / camera / "data" / path.name)

    args = [exe, "--euroc-dir", data, "--no-gui", "--offline-imu", "--vislam",
            "--record-online-odometry", "--imu-offset-s", ".001", "--fixed-imu-offset"]
    output = data / "short"
    subprocess.run([*args, "--output", output, "--max-frames", "48"], check=True)
    states = rows(output / "vislam.csv")
    path = rows(output / "online_odometry.csv")
    anchor = states[28]
    assert anchor["status"] == "fused" and anchor["has_prior"] == "1"
    for i in range(30, 36):
        state = states[i - 1]
        assert state["status"] == path[i]["status"] == "imu_bridge"
        assert path[i]["keyframe"] == path[i]["observations"] == "0"
        assert state["frame_ids"] == anchor["frame_ids"]
        assert state["zupt"] == state["pixel_factors"] == "0"
    recovered = states[35]
    assert recovered["status"] == "fused" and recovered["latest_only"] == "0"
    assert all(int(s[1:]) not in range(30, 36) for s in recovered["frame_ids"].split())
    poses = rows(output / "online_poses.csv")
    mask = np.ones(len(states), dtype=bool)
    truth = np.zeros((len(states), 3))
    with patch("evaluate_euroc.read_truth",
               return_value=(mask, truth, np.tile(np.eye(3), (len(states), 1, 1)))):
        outage, = bridge_errors(data, poses, states)
        assert outage["frames"] == 6 and outage["recovered_next_joint"]
        assert outage["duration_ms"] == 300 and outage["max_relative_cm"] < 1.
        mask[30] = False
        assert "max_relative_cm" not in bridge_errors(data, poses, states)[0]
    packets = rows(output / "imu_odometry.csv")
    assert len({s["segment"] for s in packets}) == 1
    times = [int(s["timestamp_ns"]) for s in packets]
    assert set(np.diff(times)) == {5_000_000}
    for packet in packets:
        if stamps[29] + 1_000_000 < int(packet["timestamp_ns"]) <= stamps[36] + 1_000_000:
            assert int(packet["last_update_ns"]) == stamps[29] + 1_000_000
    # A held camera observation must never be inserted in the secondary
    # history, even if the IMU has valid propagation at its timestamp.
    cfg = Path(__file__).resolve().parents[1] / "config/vislam-accuracy-stereo.yaml"
    metric = data / "short-metric"
    short_args = [v for v in args if v != "--vislam"]
    subprocess.run([*short_args, "--config", cfg, "--output", metric,
                    "--max-frames", "48"], check=True)
    history = rows(metric / "metric_history.csv")
    observed = {int(r["frame"]) for r in history}
    assert 29 in observed and 36 in observed and observed.isdisjoint(range(30, 36))
    live = rows(metric / "imu_odometry.csv")
    assert [int(r["timestamp_ns"]) for r in live] == times
    assert len({s["segment"] for s in live}) == 1
    assert all(int(r["last_update_ns"]) == stamps[29] + 1_000_000
               for r in live if stamps[29] + 1_000_000 < int(r["timestamp_ns"])
               <= stamps[36] + 1_000_000)
    # At 10x accelerometer white noise the 10 cm bound is reached at
    # 500 ms. At 1x the independent time limit trips on the next frame.
    for noise, last in ((10, 59), (1, 60)):
        failed = subprocess.run([*args, "--output", data / f"long-{noise}",
                                 "--imu-noise-scale", str(noise), "--max-frames", "66"],
                                capture_output=True, text=True)
        assert failed.returncode and f"failed at frame {last}" in failed.stderr, failed.stderr
    # No images at all for 650 ms. Do not emit stale predictions all the
    # way to the next timestamp, even though imu0 contains every packet.
    for camera in ("cam0", "cam1"):
        csv_path = data / camera / "data.csv"
        csv_path.unlink()  # only our temporary symlink
        with csv_path.open("w") as stream:
            stream.write("#timestamp [ns],filename\n")
            for t in stamps[:27] + stamps[39:]:
                stream.write(f"{t},{t}.png\n")
    for name, extra in (("offline", ["--offline-imu"]), ("paced", [])):
        output = data / name
        command = [a for a in args if a != "--offline-imu"]
        subprocess.run([*command, *extra, "--output", output, "--max-frames", "35"],
                       check=True)
        states = rows(output / "vislam.csv")
        assert states[26]["status"] == "visual_timeout" and states[-1]["status"] == "fused"
        packets = rows(output / "imu_odometry.csv")
        assert len({s["segment"] for s in packets}) == 2
        assert max(int(s["timestamp_ns"]) - int(s["last_update_ns"])
                   for s in packets) <= 500_000_000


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
    assert manifest["stereo_depth_filter"] and not manifest["weak_depth_rescue"]
    assert manifest["local_ba_schedule"]["submitted"] > 0
    for name in ("vislam.csv", "imu_odometry.csv", "trajectory_imu.csv"):
        assert not (visual / name).exists()

    for mode, flags, expected in [
        ("rescue-only", ["--no-cross-keyframe-landmarks"], (False, True, True)),
        ("strict", ["--no-weak-depth-rescue"], (True, True, False)),
        ("ungated", ["--no-stereo-depth-filter"], (True, False, False)),
    ]:
        trial = root / mode
        subprocess.run([exe, "--euroc-dir", root, "--output", trial, "--no-gui",
                        "--config", configs / "vislam-online-calibration.yaml",
                        "--offline-imu", "--max-frames", "20", *flags], check=True)
        settings = json.loads((trial / "run.json").read_text())
        assert tuple(settings[k] for k in ("cross_keyframe_landmarks",
                                          "stereo_depth_filter",
                                          "weak_depth_rescue")) == expected

    output = root / "result"
    subprocess.run([exe, "--euroc-dir", root, "--output", output, "--no-gui", "--offline-imu",
                    "--config", configs / "vislam.yaml", "--ba-window", "3",
                    "--imu-offset-s", ".001", "--fixed-imu-offset",
                    "--estimate-imu-extrinsics", "--record-online-odometry"], check=True)
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["online_vislam"] and manifest["online_preintegration"] == "tangent"
    assert manifest["vislam_window_hz"] == 0
    assert not manifest["local_ba_schedule"]["enabled"]
    assert manifest["local_ba_schedule"]["submitted"] == 0
    states = rows(output / "vislam.csv")
    first = rows(output / "online_poses.csv")
    assert [int(s["timestamp_ns"]) for s in first] == stamps
    assert all(int(s["promoted_points"]) == int(s["deferred_pixels"]) == 0
               for s in states)
    for pose in first:
        assert int(pose["global_epoch"]) == 0
        assert all(abs(float(pose["map_from_odom_t" + axis])) < 1e-8
                   for axis in "xyz")
    initial = next(s for s in states if s["status"] == "initialized")
    initial_frame = (int(initial["timestamp_ns"]) - start) // 50_000_000
    assert initial_frame < 20
    assert any(s["zupt"] == "1" for s in states)
    assert {s["status"] for s in states} == {
        "initializing", "initialized", "fused", "imu_gap"}
    fused = [s for s in states if s["status"] == "fused"]
    assert all(s["latest_only"] == "0" for s in fused)
    assert all(int(s["imu_reused"]) >= 1 and int(s["observation_hash"])
               and int(s["map_revision"]) > 0 and s["timed_out"] == "0"
               for s in fused)
    assert all(s["early_stop"] == "0" or s["warm"] == "1" for s in fused)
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
    assert all(int(s["published_steady_ns"]) == 0 for s in odometry)
    # No gravity refit on either short segment. Never leak a stale transform.
    go = ("go_tx", "go_ty", "go_tz", "go_qx", "go_qy", "go_qz", "go_qw")
    assert all([float(s[k]) for k in go] == [0, 0, 0, 0, 0, 0, 1] for s in odometry)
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

    # A physical IMU gap expires the whole metric history. It cannot be
    # treated as a short visual rejection, even on a perfectly static rig.
    accurate = root / "metric"
    # Reusing a GUI/batch output directory for online-only replay must
    # not appear to have solved a graph or scored a previous RTK trace.
    accurate.mkdir()
    previous = ("multiview.csv", "multiview_loops.csv", "multiview_coverage.csv",
                "inertial_states.csv", "pre_batch_imu.csv", "pre_batch_imu.tum",
                "runtime_evaluation.json", "rtk_evaluation.json", "tracking_snapshots.csv")
    for filename in previous:
        (accurate / filename).write_text("stale")
    subprocess.run([exe, "--euroc-dir", root, "--output", accurate, "--no-gui",
                    "--offline-imu", "--config", configs / "vislam-accuracy-stereo.yaml",
                    "--imu-offset-s", ".001", "--fixed-imu-offset",
                    "--record-online-odometry"], check=True)
    report = json.loads((accurate / "run.json").read_text())
    assert report["multiview_odometry"] and not report["inertial_ba"]
    assert not report["vi_final_executed"]
    assert not [name for name in previous if (accurate / name).exists()]
    assert report["multiview_history_noise"]["accel"] == 3.
    assert report["multiview_refinement_noise"]["accel"] == 1.5
    assert report["multiview_gyro_response_sigma"] == 0.
    assert report["multiview_gyro_rotation_sigma_rad"] == 0.
    assert report["multiview_right_yaw_sigma_rad"] == .000075
    assert not (accurate / "multiview_right_yaw.csv").exists()
    assert not (accurate / "multiview.csv").exists()
    active = rows(accurate / "metric_history.csv")
    body = rows(accurate / "online_poses.csv")
    # Keep the visual startup prefix out of the metric odometry stream.
    # Published indices stay on the original camera clock, also after a gap.
    first_frame = int(active[0]["frame"])
    assert first_frame > 0
    assert [int(r["timestamp_ns"]) for r in body] == stamps[first_frame:]
    assert [int(r["frame"]) for r in body] == list(range(first_frame, len(stamps)))
    assert all(int(r["frontend_seq"]) == int(r["frame"]) + 1 for r in body)
    assert any(r["status"] == "optimized" for r in active if int(r["frame"]) < 72)
    assert all(int(r["first_frame"]) >= 73 for r in active if int(r["frame"]) > 73)
    inertial = rows(accurate / "imu_odometry.csv")
    assert len({r["segment"] for r in inertial}) == 2
    assert [int(r["timestamp_ns"]) for r in inertial] == times
    assert all(np.linalg.norm([float(r["p"+k]) for k in "xyz"]) < .01 for r in inertial)

    # Same stream, explicit opt-in. The VI controller remains the sole
    # active solver and the legacy visual scheduler stays disabled.
    dual = root / "dual"
    subprocess.run([exe, "--euroc-dir", root, "--output", dual, "--no-gui", "--offline-imu",
                    "--config", configs / "vislam-dual-ba.yaml", "--ba-window", "3",
                    "--imu-offset-s", ".001", "--fixed-imu-offset"], check=True)
    report = json.loads((dual / "run.json").read_text())
    assert report["historical_ba"] and not manifest["historical_ba"]
    assert not report["local_ba_schedule"]["enabled"]
    events = rows(dual / "local_ba_feedback.csv")
    submitted = [e for e in events if e["submitted"] == "1"]
    assert submitted and all(e["event"] == "history_submit" for e in submitted)
    assert len(submitted) == sum(int(e["applied"]) + int(e["stale_rejected"])
                                 for e in events)
    assert any(e["applied"] == "1" for e in events)
    assert all(int(e["validated_points"]) == 0 for e in events)
    dual_states = rows(dual / "vislam.csv")
    assert any(s["status"] == "imu_gap" for s in dual_states)
    feedback = rows(dual / "map_feedback_events.csv")
    assert [r["source_reference_frame"] for r in feedback] == [
        r["frame"] for r in submitted]
    for event in feedback:
        i = int(event["source_reference_frame"])
        state = dual_states[i - 1]
        assert state["status"] == "fused"
        assert state["timestamp_ns"] == event["source_reference_timestamp_ns"]
        released = "K" + state["released_keyframe"]
        assert released in dual_states[i - 2]["frame_ids"].split()
        assert released not in state["frame_ids"].split()

    # A keyframe can lose its motion variables without being released.
    mixed = root / "mixed"
    subprocess.run([exe, "--euroc-dir", root, "--output", mixed, "--no-gui", "--offline-imu",
                    "--config", configs / "vislam-dual-ba-mixed.yaml",
                    "--ba-window", "9", "--imu-offset-s", ".001", "--profile-frontend",
                    "--fixed-imu-offset"], check=True)
    run_info = json.loads((mixed / "run.json").read_text())
    assert run_info["recent_full_states"] == 6 and run_info["historical_ba"]
    assert not manifest["recent_full_states"]
    assert all(int(row["pose_only"]) == 0 for row in states)
    timing = rows(mixed / "vislam_timing.csv")
    waits = rows(mixed / "frontend_waits.csv")
    timeline = rows(mixed / "frontend_timeline.csv")
    stages = rows(mixed / "frontend_stages.csv")
    replay = replay_summary(timeline, stages)
    assert replay["frames"] == len(stamps) and replay["pairs_per_second"] > 0
    # Include the first and last frame and reset the streak at exactly 50 ms.
    sample = [dict(frame=i, frontend_total_ms=t)
              for i, t in enumerate([52, 55, 50, 53, 54, 56])]
    stats = replay_summary(timeline[:6], sample)
    assert stats["over_50_ms"] == 5 and stats["longest_over_50_ms"] == 3
    assert stats["frontend_max_ms"] == 56
    try:
        replay_summary(timeline[:6], sample[::-1])
    except ValueError:
        pass
    else:
        raise AssertionError("Unordered stage rows passed the timing audit")
    assert len(timing) == len(stamps) - 1
    assert not (visual / "vislam_timing.csv").exists()
    for i, row in enumerate(timing, 1):
        assert int(row["frame"]) == i and int(row["request_id"]) == i + 1
        assert float(row["solve_ms"]) > 0 and float(row["finish_ms"]) >= 0
        assert float(timeline[i]["frame_start_ms"]) <= float(row["ack_ms"])
        assert float(row["ack_ms"]) <= float(timeline[i]["published_ms"])
        assert math.isclose(float(row["prepare_wait_ms"]) + float(row["install_wait_ms"]),
                            float(waits[i]["commit_ms"]), rel_tol=2e-5)
    compact = rows(mixed / "vislam.csv")
    assert any(int(row["pose_only"]) > 0 for row in compact)
    assert any(row["status"] == "imu_gap" and row["pose_only"] == "0"
               for row in compact)
    assert all(row["status"] in {"initializing", "initialized", "fused", "imu_gap"}
               for row in compact)
    for row in compact:
        ids = row["frame_ids"].split()
        k = int(row["pose_only"])
        assert int(row["nav_dims"]) == 15 * len(ids) - 9 * k
        assert all(v.startswith("K") for v in ids[:k])
        assert "K" + row["released_keyframe"] not in ids
        if k:
            assert k < len(ids) and row["has_prior"] == "1"
    for event in rows(mixed / "map_feedback_events.csv"):
        i = int(event["source_reference_frame"])
        released = "K" + compact[i - 1]["released_keyframe"]
        assert released in compact[i - 2]["frame_ids"].split()
        assert released not in compact[i - 1]["frame_ids"].split()

    # A conditional update must still publish every IMU packet and keep
    # the live marginal prior. After an IMU gap resume with a joint solve.
    throttled = root / "throttled"
    subprocess.run([exe, "--euroc-dir", root, "--output", throttled, "--no-gui",
                    "--config", configs / "vislam-online-calibration.yaml",
                    "--ba-window", "9", "--imu-offset-s", ".001",
                    "--profile-frontend", "--fixed-imu-offset"], check=True)
    settings = json.loads((throttled / "run.json").read_text())
    assert settings["vislam_window_hz"] == 10 and settings["online_calibration"]
    assert settings["cross_keyframe_landmarks"] and settings["stereo_depth_filter"]
    assert settings["weak_depth_rescue"]
    assert settings["estimate_extrinsic_rotation"] and not settings["estimate_extrinsic_translation"]
    assert not settings["estimate_time_offset"] and settings["camera_imu_offset_s"] == .001
    handoff = handoff_summary(throttled, stamps)
    updates = handoff["updates"]
    assert handoff["keyframes"]["count"] == settings["keyframes"]
    slow = rows(throttled / "vislam.csv")
    assert updates["deferred_joint_updates"] == sum(
        s["status"] == "fused" and s["catch_up"] == s["latest_only"] == "1" for s in slow)
    creation = handoff["cross_keyframe"]
    assert creation["jobs"] <= settings["keyframes"]
    assert creation["worker_total_ms"] >= 0
    assert updates["joint_retries"] == updates["accepted_retries"] == 0
    assert 9.5 <= updates["joint"]["sensor_hz"] <= 11
    assert updates["latest"]["frames"] > 0 and updates["latest"]["replay_hz"] > 0
    assert updates["joint"]["frames"] + updates["latest"]["frames"] == len(fused)
    assert all(row["translation_recovered"] == "0" for row in slow)
    assert all(row["calibration_revision"] == row["rotation_active"] ==
               row["translation_active"] == row["offset_active"] == "0" for row in slow)
    assert all(row["calibration_dims"] == "7" and row["offset_ns"] == "1000000"
               for row in slow if row["status"] == "fused")
    assert any(s["latest_only"] == s["has_prior"] == s["zupt"] == "1" for s in slow)
    gap = next(i for i, s in enumerate(slow) if s["status"] == "imu_gap")
    assert next(s for s in slow[gap:] if s["status"] == "fused")["latest_only"] == "0"
    assert all(s["optimized_points"] == "0" for s in slow if s["latest_only"] == "1")
    packets = rows(throttled / "imu_odometry.csv")
    live = [int(s["timestamp_ns"]) for s in packets]
    # Independent playback can deliver the last valid packets before a gap.
    assert live[:580] == times[:580] and live == sorted(set(live))
    assert [t for t in live if not 721 <= (t - start) // 5_000_000 <= 723] == times
    sent = [int(s["published_steady_ns"]) for s in packets]
    assert sent[0] > 0 and sent == sorted(set(sent))
    assert sent[-1] - sent[0] > 2_500_000_000
    for row in packets:
        assert (0 < int(row["scheduled_steady_ns"]) <= int(row["received_steady_ns"])
                <= int(row["published_steady_ns"]) <= int(row["record_steady_ns"]))
        assert int(row["inertial_only"]) == (
            int(row["timestamp_ns"]) - int(row["last_update_ns"]) > 500_000_000)
    assert all(math.isfinite(float(s[k])) for s in packets
               for k in ("vbx", "vby", "vbz"))

    # Exercise the independent all-frame solve on the continuous prefix.
    batch = root / "joint"
    batch_flags = ["--no-gui", "--image-mode", "rectified", "--max-frames", "70",
                   "--vislam", "--imu", "--imu-rounds", "1",
                   "--global-iterations", "4", "--imu-offset-s", ".001",
                   "--fixed-imu-offset", "--offline-imu", "--backend-threads", "1"]
    subprocess.run([exe, "--euroc-dir", root, "--output", batch, *batch_flags], check=True)
    solved = rows(batch / "inertial_states.csv")
    body = rows(batch / "trajectory_imu.csv")
    assert len(solved) == len(body) == 70
    report = (batch / "inertial_solver_round_0.txt").read_text().splitlines()
    observations = sum(int(row["observations"]) for row in rows(batch / "trajectory.csv"))
    assert "VI states: 70" in report and "IMU intervals: 69" in report
    assert observations > 0 and f"Visual observations: {observations}" in report
    for s, p in zip(solved, body):
        assert s["timestamp_ns"] == p["timestamp_ns"]
        assert [float(s[k]) for k in ("gx", "gy", "gz")] == [0., 0., 9.81]
        assert abs(float(s["bgz"]) - .04) < .001
        for axis in "xyz":
            assert abs(float(s["p" + axis]) - float(p["t" + axis])) < 1e-8
        dot = sum(float(s["q" + k]) * float(p["q" + k]) for k in "xyzw")
        assert abs(abs(dot) - 1) < 1e-8

    # Rotate the two raw triads independently. The camera extrinsic stays
    # fixed. Bias, ZUPT, propagation and full BA must see the same IMU.
    rotated = root / "rotated"
    (rotated / "imu0").mkdir(parents=True)
    for camera in ("cam0", "cam1"):
        (rotated / camera).symlink_to((root / camera).resolve(), target_is_directory=True)
    axes = rotated / "imu0/sensor.yaml"
    calibration = (imu / "sensor.yaml").read_text()
    axes.write_text(calibration + "R_IMUtoGYRO: [[0,-1,0],[1,0,0],[0,0,1]]\n"
                    "R_IMUtoACC: {rows: 3, cols: 3, data: [0,0,1,0,1,0,-1,0,0]}\n")
    (rotated / "imu0/data.csv").write_text("".join(
        f"{start + i * 5_000_000},.02,.01,.04,-9.81,0,0\n" for i in range(801)))
    check = root / "axis_check"
    subprocess.run([exe, "--euroc-dir", rotated, "--output", check, *batch_flags],
                   check=True)
    for path in ("inertial_states.csv", "imu_odometry.csv", "vislam.csv"):
        reference, actual = rows(batch / path), rows(check / path)
        assert len(reference) == len(actual) > 0
        for left, right in zip(reference, actual):
            assert left["timestamp_ns"] == right["timestamp_ns"]
            for k in ("bgx", "bgy", "bgz", "bax", "bay", "baz", "px", "py", "pz",
                      "vx", "vy", "vz", "qw", "qx", "qy", "qz", "zupt"):
                if k in left:
                    assert abs(float(left[k]) - float(right[k])) < 1e-8, (path, k)
    for invalid in ("[1,0,0,0,1,0,0,0,-1]", "[[1,0],[0,1]]",
                    "[1,0,0,0,1,0,0,0,1.2]", "[1,0,0,0,.nan,0,0,0,1]"):
        axes.write_text(calibration + f"R_IMUtoACC: {invalid}\n")
        result = subprocess.run([exe, "--euroc-dir", rotated, "--output", root / "bad_axes",
                                 *batch_flags], capture_output=True, text=True)
        assert result.returncode != 0 and "R_IMUtoACC" in result.stderr, result.stderr

    check_visual_outage(exe, root, stamps)
    packets = (imu / "data.csv").read_text().splitlines()
    # Paired gyro impulses cancel across a rejected image. Keep the last
    # committed prior and bridge over the bad image with one longer IMU edge.
    transient = packets.copy()
    for i in range(392, 400):
        for step, rate in [(0, 5.98), (10, -6.02)]:
            transient[i+step] = f"{start + (i+step)*5_000_000},.01,{rate},.04,0,0,-9.81"
    (imu / "data.csv").write_text("\n".join(transient) + "\n")
    bridge_cfg = root / "noise.yaml"
    bridge_cfg.write_text("use_imu: true\ngyro_noise_scale: 1.0\naccel_noise_scale: 10\n"
                          "gyro_walk_scale: 1.5\naccel_walk_scale: 0.8\n")
    bridge = root / "bridge"
    subprocess.run([exe, "--euroc-dir", root, "--output", bridge, "--no-gui", "--offline-imu",
                    "--config", bridge_cfg, "--ba-window", "3",
                    "--imu-offset-s", ".001", "--fixed-imu-offset", "--max-frames", "46"],
                   check=True)
    settings = json.loads((bridge / "run.json").read_text())
    assert [settings[k] for k in ("gyro_noise_scale", "accel_noise_scale",
                                  "gyro_walk_scale", "accel_walk_scale")] == [1.0, 10, 1.5, .8]
    before, refused, after = rows(bridge / "vislam.csv")[38:41]
    assert before["status"] == "fused" and before["has_prior"] == "1"
    assert refused["status"] == "visual_rejected", refused
    assert refused["gate"] in {"support", "inliers", "rotation", "translation"}
    assert refused["rejections"] == "1" and after["rejections"] == "0"
    assert refused["frame_ids"] == before["frame_ids"] and refused["has_prior"] == "1"
    assert after["status"] == "fused" and after["has_prior"] == "1", after
    assert all(int(f[1:]) != 40 for f in after["frame_ids"].split())
    continued = rows(bridge / "imu_odometry.csv")
    assert len(set(s["segment"] for s in continued)) == 1
    assert [int(s["timestamp_ns"]) for s in continued] == times[:310]

    # No compensating impulse. The old window must eventually expire,
    # but a healthy IMU stream must carry its bias to the new segment.
    sustained = transient[:401] + packets[401:]
    (imu / "data.csv").write_text("\n".join(sustained) + "\n")
    restart = root / "restart"
    subprocess.run([exe, "--euroc-dir", root, "--output", restart, "--no-gui", "--offline-imu",
                    "--config", bridge_cfg, "--ba-window", "3", "--imu-offset-s", ".001",
                    "--fixed-imu-offset", "--max-frames", "50"], check=True)
    attempts = rows(restart / "vislam.csv")[39:]
    assert [s["has_prior"] for s in attempts[:3]] == ["1", "1", "0"], attempts
    assert [s["rejections"] for s in attempts[:3]] == ["1", "2", "3"]
    resumed = attempts[3]
    assert resumed["status"] == "fused" and resumed["restart_prior"] == "1", resumed
    assert attempts[-1]["has_prior"] == "1" and attempts[-1]["restart_prior"] == "0"
    assert abs(float(resumed["bgy"]) + .02) < .001
    assert max(abs(float(resumed["ba"+axis])) for axis in "xyz") < .03
    assert len({s["segment"] for s in rows(restart / "imu_odometry.csv")}) == 2

    # With a recent independent metric fit the same rejection may rebuild
    # the short window without restarting odometry. The first new prediction
    # must cover the whole interval since the previous accepted exposure.
    continuity_cfg = root / "continuous.yaml"
    continuity_cfg.write_text(bridge_cfg.read_text() + "multiview_odometry: true\n")
    continuous = root / "continuous"
    subprocess.run([exe, "--euroc-dir", root, "--output", continuous, "--no-gui",
                    "--offline-imu", "--config", continuity_cfg, "--ba-window", "3",
                    "--imu-offset-s", ".001", "--fixed-imu-offset",
                    "--max-frames", "50"], check=True)
    before, *attempts = rows(continuous / "vislam.csv")[38:43]
    assert [s["status"] for s in attempts] == ["visual_rejected"] * 3 + ["fused"]
    assert attempts[-1]["restart_prior"] == "1"
    history = rows(continuous / "metric_history.csv")
    rejected = {r["timestamp_ns"] for r in attempts[:3]}
    assert rejected.isdisjoint(r["timestamp_ns"] for r in history)
    assert any(r["timestamp_ns"] == attempts[-1]["timestamp_ns"] and int(r["updates"]) > 0
               for r in history)
    resumed = rows(continuous / "imu_odometry.csv")
    assert len({s["segment"] for s in resumed}) == 1
    assert [int(s["timestamp_ns"]) for s in resumed] == times[:350]
    previous = int(before["timestamp_ns"]) + 1_000_000
    recovered = int(attempts[-1]["timestamp_ns"]) + 1_000_000
    bridged = [s for s in resumed if previous < int(s["timestamp_ns"]) <= recovered]
    assert len(bridged) == 40
    assert all(int(s["last_update_ns"]) == previous for s in bridged)

    # A brief gyro error disagrees with the stationary camera on the first
    # conditional frame. Recover from the original prior in the same segment.
    for i in range(152, 160):
        packets[i] = f"{start + i * 5_000_000},.01,1.0,.04,0,0,-9.81"
    (imu / "data.csv").write_text("\n".join(packets) + "\n")
    retry = root / "retry"
    subprocess.run([exe, "--euroc-dir", root, "--output", retry, "--no-gui", "--offline-imu",
                    "--config", configs / "vislam-mixed-15hz.yaml", "--ba-window", "9",
                    "--imu-offset-s", ".001", "--fixed-imu-offset", "--max-frames", "19",
                    "--profile-frontend"], check=True)
    recovered = rows(retry / "vislam.csv")
    assert recovered[15]["joint_retry"] == "1" and recovered[15]["latest_only"] == "0"
    assert all(row["status"] == "fused" for row in recovered[14:])
    counts = handoff_summary(retry, stamps[:19])["updates"]
    assert counts["joint_retries"] == counts["accepted_retries"] == 1
    assert [int(s["timestamp_ns"]) for s in rows(retry / "imu_odometry.csv")] == times[:40]

    # Invalid settings and missing IMU input must not silently change backend.
    bad = root / "bad.yaml"
    command = [exe, "--euroc-dir", demo, "--output", root / "invalid",
               "--no-gui", "--max-frames", "2"]
    def reject(args, expected):
        result = subprocess.run(command + args, capture_output=True, text=True)
        assert result.returncode != 0 and expected in result.stderr, result.stderr

    reject(["--config", configs / "vislam.yaml"], "Missing raw IMU calibration")
    reject(["--config", configs / "visual.yaml", "--offline-imu"], "requires online VISLAM")
    reject(["--config", configs / "visual.yaml", "--vislam"], "conflicts")
    reject(["--imu", "--config", configs / "visual.yaml"], "conflicts")
    reject(["--vislam-midpoint", "--config", configs / "vislam.yaml"], "Conflicting")
    for text, reason in [("use_imu: maybe", "use_imu"),
                         ("use_imu: true\nstereo_depth_filter: maybe", "stereo_depth_filter"),
                         ("use_imu: true\nweak_depth_rescue: 1\nweak_depth_rescue: 0", "Duplicate"),
                         ("use_imu: true\nstereo_depth_filter: false\nweak_depth_rescue: true", "requires stereo_depth_filter"),
                         ("use_imu: false\ngyro_noise_scale: 1", "use_imu"),
                         ("use_imu: true\nmultiview_history_noise: {accel: 3}", "multiview_odometry"),
                         ("use_imu: true\nmultiview_history_noise: 2", "noise map"),
                         ("use_imu: true\nmultiview_refinement_noise: {gyro: 0}", "noise.gyro"),
                         ("use_imu: true\nmultiview_history_noise: {accel: 3, accel: 1}", "noise.accel"),
                         ("use_imu: true\nmultiview_history_noise: {acc: 2}", "noise.acc"),
                         ("use_imu: true\nmultiview_right_yaw_sigma_rad: .2", "right_yaw_sigma_rad"),
                         ("use_imu: false\nmultiview_right_yaw_sigma_rad: .001", "use_imu"),
                         ("use_imu: true\nmultiview_gyro_rotation_sigma_rad: .002", "gyro_rotation_sigma_rad"),
                         ("use_imu: true\nmultiview_odometry: true\nmultiview_gyro_rotation_sigma_rad: .002\nonline_calibration: true", "gyro_rotation_sigma_rad"),
                         ("use_imu: true\nmultiview_odometry: true\nmultiview_gyro_rotation_sigma_rad: .02", "gyro_rotation_sigma_rad"),
                         ("use_imu: true\nmultiview_gyro_response_sigma: .3", "gyro_response_sigma"),
                         ("use_imu: false\nmultiview_gyro_response_sigma: .001", "use_imu"),
                         ("use_imu: true\ngyro_walk_scale: 0", "Invalid IMU noise"),
                         ("use_imu: true\naccel_walk_scale: .nan", "accel_walk_scale"),
                         ("use_imu: true\nonline_calibration: maybe", "online_calibration"),
                         ("use_imu: true\ncalibration_update_hz: 0", "calibration_update_hz"),
                         ("use_imu: true\ntime_offset_prior_sigma: -1", "time_offset_prior_sigma"),
                         ("use_imu: true\ntime_offset: .nan", "time_offset"),
                         ("use_imu: true\nestimate_extrinsic_translation: 2", "estimate_extrinsic_translation"),
                         ("use_imu: false\nonline_calibration: true", "use_imu"),
                         ("use_imu: true\nonline_calibration: true\nestimate_time_offset: false", "free parameter"),
                         ("use_imu: false\nvislam_window_hz: 15", "vislam_window_hz"),
                         ("use_imu: true\nvislam_window_hz: -1", "vislam_window_hz"),
                         ("use_imu: true\nvislam_window_hz: 1.5", "vislam_window_hz"),
                         ("use_imu: true\nvislam_window_hz: 15\nvislam_window_hz: 10", "duplicate"),
                         ("use_imu: false\nrecent_full_states: 6", "recent_full_states"),
                         ("use_imu: true\nrecent_full_states: 1", "recent_full_states"),
                         ("use_imu: true\nrecent_full_states: bad", "recent_full_states"),
                         ("use_imu: true\nrecent_full_states: 6\nrecent_full_states: 8", "duplicate"),
                         ("use_imu: false\nhistorical_ba: true", "historical_ba"),
                         ("use_imu: true\nhistorical_ba: maybe", "historical_ba"),
                         ("use_imu: true\nhistorical_ba: true\nhistorical_ba: false", "duplicate"),
                         ("use_imu: true\nuse_imu: false", "duplicate"),
                         ("use_imu: true\npreintegration: unknown", "preintegration"),
                         ("preintegration: tangent", "use_imu")]:
        bad.write_text(text + "\n")
        reject(["--config", bad], reason)


if __name__ == "__main__":
    test_segment_transitions()
    test_body_errors_after_reset()
    test_imu_vi_separation()
    test_common_clock()
    test_accuracy_checks()
    with tempfile.TemporaryDirectory() as directory:
        run(sys.argv[1], Path(sys.argv[2]).resolve(), Path(directory))
