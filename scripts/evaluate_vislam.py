#!/usr/bin/env python3
"""Compare EuRoC stereo runs, keeping camera and IMU coverage separate."""

import argparse
import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import evaluate_euroc


def sensor_times(dataset, name):
    with (dataset / name / "data.csv").open() as stream:
        return np.array([int(row[0]) for row in csv.reader(stream)
                         if row and not row[0].startswith("#")], dtype=np.int64)


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def body_errors(dataset, stamps, positions, rotations, segment, refits=None):
    """Score IMU poses directly against body truth on the IMU clock."""
    mask, truth, truth_rotation = evaluate_euroc.read_truth(dataset, stamps, body=True)
    if not mask.any():
        return {}
    rotations = rotations[mask]
    positions = positions[mask]
    # EuRoC truth is Z-up. Compare down vectors in body coordinates,
    # independent of yaw and before any trajectory alignment.
    down = np.einsum("ij,ij->i", rotations[:, 2], -truth_rotation[:, 2])
    tilt = np.rad2deg(np.arccos(np.clip(down, -1, 1)))
    reference = evaluate_euroc.reference_segments(dataset, stamps[mask])
    _, groups = np.unique(np.column_stack((segment[mask], reference)), axis=0,
                          return_inverse=True)
    t, r = evaluate_euroc.relative_errors(stamps[mask], positions, rotations,
                                          truth, truth_rotation, segments=groups.ravel())
    result = dict(truth_samples=len(truth), tilt_rmse_deg=evaluate_euroc.summarize(tilt)["rmse"])
    if len(t):
        result.update(translation_rpe_1s_cm=100 * evaluate_euroc.summarize(t)["rmse"],
                      rotation_rpe_1s_deg=evaluate_euroc.summarize(r)["rmse"])
    if refits is not None and len(r):
        # Keep the headline score intact. Stratify the exact same 1 s pairs
        # by whether the estimator has changed gravity frame between them.
        same = np.unique(np.column_stack((groups.ravel(), refits[mask])),
                         axis=0, return_inverse=True)[1].ravel()
        _, within = evaluate_euroc.relative_errors(
            stamps[mask], positions, rotations, truth, truth_rotation, segments=same)
        crossing = len(r) - len(within)
        result["cross_refit_pairs"] = crossing
        if crossing:
            result["cross_refit_rotation_rpe_1s_deg"] = float(
                np.sqrt(max(0., r @ r - within @ within) / crossing))
        if len(within):
            result["within_refit_rotation_rpe_1s_deg"] = float(
                np.sqrt(np.mean(within**2)))
    if len(set(segment)) == 1:
        aligned, _ = evaluate_euroc.trajectory_alignment(positions, truth, False)
        errors = np.linalg.norm(aligned - truth, axis=1)
        result["ate_cm"] = 100 * evaluate_euroc.summarize(errors)["rmse"]
    return result


def common_body_errors(dataset, poses, states, stamps, positions, segments):
    """Compare first publications at the same IMU origin and sensor times."""
    if len(stamps) < 2:
        return {}
    offsets = {int(s["timestamp_ns"]): int(s["offset_ns"]) for s in states
               if s["status"] in ("initialized", "fused")}
    samples = [p for p in poses if int(p["timestamp_ns"]) in offsets]
    if not samples:
        return {}
    camera = np.array([int(p["timestamp_ns"]) for p in samples], dtype=np.int64)
    query = camera + np.array([offsets[t] for t in camera], dtype=np.int64)
    if (np.diff(query) <= 0).any():
        raise ValueError("Non-monotonic calibrated image clock")
    hi = np.searchsorted(stamps, query).clip(0, len(stamps) - 1)
    lo = np.where(stamps[hi] == query, hi, np.maximum(0, hi - 1))
    span = stamps[hi] - stamps[lo]
    # Do not bridge restarts, missing packets or extrapolate beyond a stream.
    valid = ((query >= stamps[lo]) & (query <= stamps[hi]) &
             (segments[lo] == segments[hi]) & (span <= 10_000_000))
    if not valid.any():
        return {}
    vi = np.array([[float(p["odom_from_body_t" + axis]) for axis in "xyz"]
                   for p in samples])[valid]
    fraction = ((query[valid] - stamps[lo[valid]]) /
                np.maximum(1, span[valid]))[:, None]
    imu = positions[lo[valid]] + fraction * (positions[hi[valid]] - positions[lo[valid]])
    mask, truth, _ = evaluate_euroc.read_truth(dataset, query[valid], body=True)
    result = dict(vi_samples=len(samples), paired_samples=int(valid.sum()),
                  truth_samples=len(truth))
    def errors(select):
        metrics = {}
        for name, path in (("vi", vi), ("imu", imu)):
            aligned, _ = evaluate_euroc.trajectory_alignment(
                path[mask][select], truth[select], False)
            metrics[name + "_ate_cm"] = float(100 * np.sqrt(
                np.mean(np.sum((aligned - truth[select]) ** 2, axis=1))))
        metrics["imu_minus_vi_cm"] = metrics["imu_ate_cm"] - metrics["vi_ate_cm"]
        return metrics

    labels = segments[lo[valid]][mask]
    if len(np.unique(segments)) > 1:
        # Independent origins cannot be stitched into a single ATE. Keep
        # diagnostics for each segment, never average them for acceptance.
        result["by_segment"] = []
        for label in np.unique(labels):
            select = labels == label
            part = dict(segment=int(label), truth_samples=int(select.sum()))
            if select.sum() >= 3:
                part.update(errors(select))
            result["by_segment"].append(part)
    elif len(truth) >= 3:
        result.update(errors(slice(None)))
    return result


def bias_errors(dataset, fused):
    """Compare body-axis biases to EuRoC reference estimates on the IMU clock."""
    if not fused:
        return {}
    with (dataset / "state_groundtruth_estimate0/data.csv").open() as stream:
        rows = [r for r in csv.reader(stream) if r and not r[0].startswith("#")]
    if not rows or any(len(r) < 17 for r in rows):
        return {}
    stamps = np.array([int(r[0]) for r in rows], dtype=np.int64)
    bias = np.array([r[11:17] for r in rows], dtype=float)
    times = np.array([int(s["timestamp_ns"]) + int(s["offset_ns"])
                      for s in fused], dtype=np.int64)
    mask = ((times >= stamps[0]) & (times <= stamps[-1]) &
            (evaluate_euroc.reference_segments(dataset, times) >= 0))
    if not mask.any() or not np.isfinite(bias).all():
        return {}
    measured = np.array([[s[k] for k in ("bgx", "bgy", "bgz", "bax", "bay", "baz")]
                         for s in fused], dtype=float)
    ref = np.column_stack([np.interp(times[mask] - stamps[0], stamps - stamps[0], col)
                           for col in bias.T])
    error = measured[mask] - ref
    return dict(bias_samples=len(error),
                gyro_bias_rmse_rad_s=float(np.sqrt(np.mean(np.sum(error[:, :3]**2, axis=1)))),
                accel_bias_rmse_m_s2=float(np.sqrt(np.mean(np.sum(error[:, 3:]**2, axis=1)))))


def inertial_summary(dataset, directory, frontend):
    states = read_rows(directory / "vislam.csv")
    initialized = next((s for s in states if s["status"] == "initialized"), None)
    summary = {
        "states": dict(Counter(s["status"] for s in states)),
        "prior_frames": sum(int(s["has_prior"]) for s in states),
        "zupt_frames": sum(int(s["zupt"]) for s in states),
    }
    fused = [s for s in states if s["status"] == "fused"]
    summary.update(bias_errors(dataset, fused))
    if fused and "parallax_rad" in fused[0]:
        for s in fused:
            members = s["frame_ids"].split()
            ids = [int(m[1:]) for m in members]
            if "pose_only" in s:
                k = int(s["pose_only"])
                # A normal append can leave the new frame outside the
                # previous prior. All compact poses and the first full state
                # on their IMU boundary must still be covered.
                if (not 0 <= k < len(ids)
                        or any(not m.startswith("K") for m in members[:k])
                        or int(s["nav_dims"]) != 15 * len(ids) - 9 * k
                        or (k and int(s["prior_states"]) <= k)
                        or int(s["released_keyframe"]) in ids):
                    raise ValueError(f"Invalid mixed VI layout at {s['timestamp_ns']}")
            retained = [int(s[k]) for k in ("protected_id", "partner_id")]
            dropped = [int(s["dropped_id"]), int(s.get("expired_id", -1))]
            if (not ids or ids != sorted(set(ids)) or len(ids) != int(s["states"])
                    or sum(m.startswith("K") for m in members) != int(s["keyframes"])
                    or sum(m.startswith("F") for m in members) != int(s["ordinary"])
                    or any(f"K{i}" not in members for i in retained if i >= 0)
                    or any(i in ids for i in dropped)
                    or int(s["prior_states"]) > len(ids)
                    or (max(dropped) >= 0 and int(s["prior_states"]) != len(ids))):
                raise ValueError(f"Invalid VISLAM window at {s['timestamp_ns']}")
        supported = [s for s in fused if int(s["shared_points"]) >= 6]
        summary["window"] = {
            "max_" + k: max(int(s[k]) for s in fused)
            for k in ("keyframes", "ordinary", "optimized_points", "pixel_factors",
                      "prior_states")
        }
        summary["window"].update(
            median_optimized_points=float(np.median([int(s["optimized_points"]) for s in fused])),
            supported_baseline_frames=len(supported),
            max_baseline_age_frames=max(
                (int(s["frame_ids"].split()[-1][1:]) - int(s["protected_id"])
                 for s in supported), default=0))
        if "fixed_pixels" in fused[0]:
            for s in fused:
                if (not 0 <= int(s["fixed_pixels"]) <= int(s["pixel_factors"])
                        or int(s["rejected_pixels"]) < 0 or int(s["weak_axes"]) not in range(3)):
                    raise ValueError(f"Invalid VI support at {s['timestamp_ns']}")
            summary["window"].update(
                median_fixed_pixels=float(np.median([int(s["fixed_pixels"]) for s in fused])),
                rejected_pixels=sum(int(s["rejected_pixels"]) for s in fused),
                weak_axis_counts=dict(sorted(Counter(int(s["weak_axes"]) for s in fused).items())),
                refit_frames=sorted({int(s["refined_at"]) for s in fused
                                     if int(s["refined_at"]) >= 0}))
        if "held_out" in fused[0]:
            summary["window"].update(
                median_held_out=float(np.median([int(s["held_out"]) for s in fused])),
                blocked_point_updates=sum(int(s["blocked_points"]) for s in fused))
        if "gyro_restored" in fused[0]:
            summary["window"]["gyro_restores"] = sum(
                int(s["gyro_restored"]) for s in fused)
        if "translation_recovered" in fused[0]:
            summary["window"]["translation_recoveries"] = sum(
                int(s["translation_recovered"]) for s in fused)
        if "promoted_points" in fused[0]:
            if any(not 0 <= int(s["promoted_points"]) <= int(s["optimized_points"])
                   for s in fused):
                raise ValueError("Invalid depth promotion count")
            summary["window"]["depth_promotions"] = sum(
                int(s["promoted_points"]) for s in fused)
        if "imu_reused" in fused[0]:
            for s in fused:
                if (int(s["imu_reused"]) < 1 or int(s["imu_integrated"]) < 0
                        or int(s["deferred_pixels"]) < 0 or int(s["solver_steps"]) < 0
                        or (s["early_stop"] == "1" and s["warm"] != "1")
                        or (s["timed_out"] == "1" and int(s["solver_steps"]) == 0)):
                    raise ValueError(f"Invalid VI solve counters at {s['timestamp_ns']}")
            counts = {k: sum(int(s[k]) for s in fused) for k in (
                "imu_reused", "imu_integrated", "deferred_pixels",
                "warm", "early_stop", "polished", "timed_out")}
            counts["cache_hit_fraction"] = counts["imu_reused"] / (
                counts["imu_reused"] + counts["imu_integrated"])
            counts["early_without_polish"] = sum(
                s["early_stop"] == "1" and s["polished"] == "0" for s in fused)
            counts["step_counts"] = dict(sorted(Counter(
                int(s["solver_steps"]) for s in fused).items()))
            summary["window"]["solve"] = counts
        if "pose_only" in fused[0]:
            compact = [int(s["pose_only"]) for s in fused]
            dims = [int(s["nav_dims"]) for s in fused]
            full = [int(s["states"]) - k for s, k in zip(fused, compact)]
            summary["window"].update(
                partial_frames=sum(k > 0 for k in compact),
                max_pose_only=max(compact),
                full_state_counts=dict(sorted(Counter(full).items())),
                median_nav_dims=float(np.median(dims)),
                max_nav_dims=max(dims),
                mean_saved_nav_dims=9 * float(np.mean(compact)))
    if initialized is None:
        return summary
    # The final trajectory is transformed with the last committed rig.
    # Live odometry already carries physical timestamps and uses its own anchor.
    final = fused[-1] if fused else initialized
    summary.update(offset_ns=int(final["offset_ns"]),
                   scale=float(initialized["metric_scale"]))
    if "calibration_revision" in final:
        def rig_at(row):
            q = [float(row[k]) for k in ("qbc_x", "qbc_y", "qbc_z", "qbc_w")]
            t = np.array([float(row[k]) for k in ("tbc_x", "tbc_y", "tbc_z")])
            return Rotation.from_quat(q), t
        r0, t0 = rig_at(initialized)
        r1, t1 = rig_at(final)
        summary["calibration"] = dict(
            initial_offset_ns=int(initialized["offset_ns"]),
            final_offset_ns=int(final["offset_ns"]),
            revisions=int(final["calibration_revision"]),
            rotation_change_deg=float(np.degrees((r1 * r0.inv()).magnitude())),
            translation_change_mm=float(1000 * np.linalg.norm(t1 - t0)),
            **{key: sum(int(row[key]) for row in fused) for key in
               ("offset_active", "rotation_active", "translation_active",
                "calibration_frozen", "calibration_retry")})
    if not frontend:
        times, p, r, valid, _ = evaluate_euroc.read_estimates(directory / "trajectory_imu.csv")
        if not valid.all():
            raise ValueError("Invalid body trajectory")
        summary["final_body"] = body_errors(dataset, times + summary["offset_ns"], p, r,
                                            np.zeros_like(times))
    odometry = read_rows(directory / "imu_odometry.csv")
    if not odometry:
        return summary
    sensor = sensor_times(dataset, "imu0")
    stamps = np.array([int(s["timestamp_ns"]) for s in odometry], dtype=np.int64)
    updates = np.array([int(s["last_update_ns"]) for s in odometry], dtype=np.int64)
    segment = np.array([int(s["segment"]) for s in odometry])
    if not (np.isin(stamps, sensor).all() and (np.diff(stamps) > 0).all()
            and (updates < stamps).all() and (np.diff(segment) >= 0).all()):
        raise ValueError("Invalid IMU sequence or correction timestamps")
    # Include missing prefixes and tails. Initial and final camera times are
    # mapped into the IMU clock with their own committed offsets.
    accepted = [int(s["timestamp_ns"]) + int(s["offset_ns"]) for s in states
                if s["status"] in ("initialized", "fused")]
    if len(accepted) >= 2:
        expected = sensor[(sensor > accepted[0]) & (sensor <= accepted[-1])]
        summary["packet_gaps"] = int(len(np.setdiff1d(expected, stamps)))
    intervals = np.diff(stamps)[np.diff(segment) == 0]
    values = np.array([[float(s[k]) for k in ("px", "py", "pz", "qx", "qy", "qz", "qw")]
                       for s in odometry])
    if (not np.isfinite(values).all() or
            not np.allclose(np.linalg.norm(values[:, 3:], axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid IMU pose")
    rotations = evaluate_euroc.matrix(Rotation.from_quat(values[:, 3:]))
    if "vbx" in odometry[0]:
        velocities = np.array([[float(row[k]) for k in
                                ("vx", "vy", "vz", "vbx", "vby", "vbz")]
                               for row in odometry])
        body = np.einsum("nji,nj->ni", rotations, velocities[:, :3])
        if not np.isfinite(velocities).all() or not np.allclose(body, velocities[:, 3:]):
            raise ValueError("Inconsistent IMU body velocity")
    if "inertial_only" in odometry[0]:
        degraded = np.array([int(s["inertial_only"]) for s in odometry])
        if not np.array_equal(degraded, stamps - updates > 500_000_000):
            raise ValueError("Inconsistent inertial-only status")
        summary["inertial_only_packets"] = int(degraded.sum())
    if "published_steady_ns" in odometry[0]:
        published = np.array([int(row["published_steady_ns"]) for row in odometry],
                             dtype=np.int64)
        if published.any():
            if (published <= 0).any() or (np.diff(published) <= 0).any():
                raise ValueError("Invalid IMU publication clock")
            elapsed = np.diff(published)[np.diff(segment) == 0] * 1e-6
            if len(elapsed):
                def distribution(ms):
                    return dict(zip(("p50", "p95", "p99", "max"),
                                    np.percentile(ms, [50, 95, 99, 100]).tolist()))

                publication = summary["publication"] = dict(
                    mean_hz=1000. / float(elapsed.mean()),
                    interval_ms=distribution(elapsed),
                    intervals_over_10_ms=int((elapsed > 10.).sum()),
                    prediction_age_p95_ms=float(np.percentile(stamps - updates, 95)) * 1e-6)
                if "scheduled_steady_ns" in odometry[0]:
                    scheduled, received, record = (
                        np.array([int(s[key]) for s in odometry], dtype=np.int64)
                        for key in ("scheduled_steady_ns", "received_steady_ns",
                                    "record_steady_ns"))
                    if not ((scheduled > 0) & (scheduled <= received) &
                            (received <= published) & (published <= record)).all():
                        raise ValueError("Invalid IMU propagation or recording timestamps")
                    # The callback and recorder consume independently. Recorder
                    # dispatch includes queueing, but excludes file I/O itself.
                    publication.update(
                        wakeup_lag_ms=distribution((received - scheduled) * 1e-6),
                        propagation_ms=distribution((published - received) * 1e-6),
                        scheduled_to_publish_ms=distribution((published - scheduled) * 1e-6),
                        record_queue_ms=distribution((record - published) * 1e-6),
                        record_interval_ms=distribution(
                            np.diff(record)[np.diff(segment) == 0] * 1e-6))
    refits = None
    if "refined_at" in states[0]:
        by_time = {int(s["timestamp_ns"]) + int(s["offset_ns"]): int(s["refined_at"])
                   for s in states if s["status"] in ("initialized", "fused")}
        if all(t in by_time for t in updates):
            refits = np.array([by_time[t] for t in updates])
    if "go_qw" in odometry[0]:
        keys = ("go_tx", "go_ty", "go_tz", "go_qx", "go_qy", "go_qz", "go_qw")
        transform = np.array([[float(s[k]) for k in keys] for s in odometry])
        if (not np.isfinite(transform).all() or
                not np.allclose(np.linalg.norm(transform[:, 3:], axis=1), 1, atol=1e-5)):
            raise ValueError("Invalid gravity-from-odometry transform")
        go = evaluate_euroc.matrix(Rotation.from_quat(transform[:, 3:]))
        gravity_xyz = np.einsum("nij,nj->ni", go, values[:, :3]) + transform[:, :3]
        summary["gravity_odometry"] = body_errors(
            dataset, stamps, gravity_xyz, go @ rotations, segment, refits)
    first = directory / "online_poses.csv"
    if first.exists():
        poses = read_rows(first)
        if [p["timestamp_ns"] for p in poses[1:]] != [s["timestamp_ns"] for s in states]:
            raise ValueError("Online body poses do not cover the VI state timeline")
        summary["common_body"] = common_body_errors(
            dataset, poses, states, stamps, values[:, :3], segment)
    summary.update(imu_samples=len(stamps), segments=len(set(segment)),
                   imu_median_hz=1e9 / float(np.median(intervals)) if len(intervals) else None,
                   max_prediction_age_ms=float((stamps - updates).max()) * 1e-6,
                   odometry=body_errors(dataset, stamps, values[:, :3], rotations, segment, refits))
    return summary


def replay_summary(timeline, stages):
    """Measure replay capacity including startup, excluding final map processing."""
    if not timeline or len(timeline) != len(stages):
        raise ValueError("Missing frontend timing rows")
    clock = np.array([[float(row[k]) for k in (
        "before_frame_ms", "frame_start_ms", "image_ready_ms",
        "published_ms", "next_ready_ms")] for row in timeline])
    duration = clock[-1, 3] - clock[0, 0]
    totals = np.array([float(row["frontend_total_ms"]) for row in stages])
    if (not np.isfinite(clock).all() or (np.diff(clock.ravel()) < 0).any()
            or duration <= 0 or not np.isfinite(totals).all() or (totals < 0).any()
            or any(int(t["frame"]) != i or int(s["frame"]) != i
                   for i, (t, s) in enumerate(zip(timeline, stages)))):
        raise ValueError("Invalid frontend replay timeline")
    # Use the original high-resolution stage measurements for the 20 Hz
    # target. The absolute CSV clock can round long sequences to whole ms.
    late = totals > 50.
    longest = streak = 0
    for missed in late:
        streak = streak + 1 if missed else 0
        longest = max(longest, streak)
    return dict(frames=len(totals), elapsed_ms=float(duration),
                pairs_per_second=1000. * len(totals) / float(duration),
                frontend_max_ms=float(totals.max()),
                over_50_ms=int(late.sum()), longest_over_50_ms=longest)


def window_update_summary(times, timeline, stages, states, timing):
    """Count accepted updates on camera time and on the replay clock.

    Include the interval ending at each fused frame. A restart or missing
    measurement contributes neither a solve nor its preceding interval.
    """
    fused = [i for i, row in enumerate(states) if row["status"] == "fused"]
    if not fused:
        return {}
    if any(states[i]["latest_only"] not in ("0", "1") for i in fused):
        raise ValueError("Invalid VI update type")
    sensor_s = sum(int(times[i+1]) - int(times[i]) for i in fused) * 1e-9
    wall_s = sum(float(timeline[i+1]["published_ms"]) -
                 float(timeline[i]["published_ms"]) for i in fused) * 1e-3
    if sensor_s <= 0 or wall_s <= 0:
        raise ValueError("Invalid VI measurement duration")

    def stats(values):
        a = np.asarray(values, dtype=float)
        if not np.isfinite(a).all() or (a < 0).any():
            raise ValueError("Invalid VI update timing")
        return dict(mean=float(a.mean()), p50=float(np.median(a)),
                    p95=float(np.percentile(a, 95)))

    summary = {}
    if "catch_up" in states[0]:
        summary["deferred_joint_updates"] = sum(
            states[i]["catch_up"] == "1" and states[i]["latest_only"] == "1"
            for i in fused)
    if "joint_retry" in states[0]:
        retries = [row for row in states if row["joint_retry"] == "1"]
        if any(row["latest_only"] != "0" for row in retries):
            raise ValueError("Conditional solve reported as a joint retry")
        summary["joint_retries"] = len(retries)
        summary["accepted_retries"] = sum(row["status"] == "fused" for row in retries)
    for flag, mode in (("0", "joint"), ("1", "latest")):
        indices = [i for i in fused if states[i]["latest_only"] == flag]
        count = len(indices)
        item = dict(frames=count, sensor_hz=count / sensor_s, replay_hz=count / wall_s)
        if count:
            item["frontend_total_ms"] = stats([stages[i+1]["frontend_total_ms"] for i in indices])
            item["solve_ms"] = stats([timing[i]["solve_ms"] for i in indices])
            for key in ("ceres_ms", "linear_ms", "marginalization_ms"):
                item[key] = stats([states[i][key] for i in indices])
        summary[mode] = item
    summary["outside_solve_ms"] = stats([
        float(stages[i+1]["frontend_total_ms"]) - float(timing[i]["solve_ms"]) for i in fused])
    return summary


def handoff_summary(directory, times):
    """Audit the per-frame VI handoff and the independent history receipts."""
    timing = read_rows(directory / "vislam_timing.csv")
    waits = read_rows(directory / "frontend_waits.csv")
    timeline = read_rows(directory / "frontend_timeline.csv")
    states = read_rows(directory / "vislam.csv")
    n = len(times)
    if not (len(waits) == len(timeline) == n and len(timing) == len(states) == n - 1):
        raise ValueError("Incomplete VI transaction log")
    for i, row in enumerate(timing, 1):
        if (any(int(r["frame"]) != i for r in (row, waits[i], timeline[i]))
                or int(row["request_id"]) != i + 1
                or int(states[i-1]["timestamp_ns"]) != times[i]
                or not float(timeline[i]["frame_start_ms"]) <= float(row["ack_ms"])
                <= float(timeline[i]["published_ms"])
                or not np.isclose(float(row["prepare_wait_ms"]) + float(row["install_wait_ms"]),
                                  float(waits[i]["commit_ms"]), rtol=2e-5)):
            raise ValueError(f"Inconsistent VI handoff at frame {i}")

    def percentiles(values):
        a = np.asarray(values, dtype=float)
        if not np.isfinite(a).all() or (a < 0).any():
            raise ValueError("Invalid VI timing")
        return dict(zip(("p50", "p95", "p99"), np.percentile(a, [50, 95, 99]).tolist()))

    summary = {"transactions": len(timing)}
    events = directory / "keyframe_events.csv"
    if events.exists():
        ids = sorted({int(row["frame"]) for row in read_rows(events)
                      if row["stage"] == "processed"})
        summary["keyframes"] = dict(
            count=len(ids), adjacent=sum(b == a + 1 for a, b in zip(ids, ids[1:])))
    creation = directory / "landmark_creation.csv"
    if creation.exists():
        rows = read_rows(creation)
        jobs = [row for row in rows if row["status"] in ("applied", "no_points")]
        elapsed = [float(row["compute_ms"]) for row in jobs]
        summary["cross_keyframe"] = dict(
            jobs=len(jobs), statuses=dict(Counter(row["status"] for row in rows)),
            worker_total_ms=sum(elapsed),
            worker_ms=percentiles(elapsed) if jobs else {},
            lk_created=sum(int(row["lk_created"]) for row in jobs),
            orb_created=sum(int(row["orb_created"]) for row in jobs))
    if timing:
        for key in ("prepare_wait_ms", "solve_ms", "install_wait_ms", "finish_ms"):
            summary[key] = percentiles([r[key] for r in timing])
        summary["commit_wait_ms"] = percentiles([r["commit_ms"] for r in waits[1:]])
        stages = read_rows(directory / "frontend_stages.csv")
        summary["replay"] = replay_summary(timeline, stages)
        if "latest_only" in states[0]:
            summary["updates"] = window_update_summary(times, timeline, stages, states, timing)
        if "overlap_ms" in timing[0]:
            overlap = [float(row["overlap_ms"]) for row in timing]
            summary["overlap"] = dict(frames=sum(t > 0 for t in overlap),
                                      total_ms=sum(overlap),
                                      reused=sum(int(r["flow_reused"]) for r in timing))
        # The last row repeats published_ms because no next frame exists.
        summary["next_frame_ms"] = percentiles([
            float(row["next_ready_ms"]) - float(row["before_frame_ms"])
            for row in timeline[:-1]])
        summary["frontend_total_ms"] = percentiles([r["frontend_total_ms"] for r in stages])
        queued = [float(r["history_age_ms"]) for r in timing if float(r["history_age_ms"]) > 0]
        if queued:
            summary["history_age_at_install_ms"] = percentiles(queued)
    events = directory / "local_ba_feedback.csv"
    history = [r for r in read_rows(events) if r["event"] == "history_submit"] if events.exists() else []
    submitted = [int(r["frame"]) for r in history if r["submitted"] == "1"]
    feedback = read_rows(directory / "map_feedback_events.csv")
    if (submitted != [int(r["source_reference_frame"]) for r in feedback]
            or submitted != sorted(set(submitted))):
        raise ValueError("Missing, unordered or duplicate history BA receipts")
    for i, receipt in zip(submitted, feedback):
        released = "K" + states[i-1]["released_keyframe"]
        if (i < 2 or states[i-1]["status"] != "fused"
                or int(receipt["source_reference_timestamp_ns"]) != times[i]
                or released not in states[i-2]["frame_ids"].split()
                or released in states[i-1]["frame_ids"].split()):
            raise ValueError(f"Invalid history BA handoff at frame {i}")
    summary["history"] = dict(submitted=len(submitted),
                              busy=sum(int(r["busy"]) for r in history),
                              skipped=sum(int(r["skipped"]) for r in history),
                              receipts=dict(Counter(r["status"] for r in feedback)))
    return summary


def compare(dataset, directory, frontend, max_frames=None, online=False):
    name = "frontend_finished.csv" if frontend else "trajectory.csv"
    if online:
        name = "online_odometry.csv"
    path = directory / name
    metrics = evaluate_euroc.evaluate(dataset, path, max_frames=max_frames)
    pairs = np.intersect1d(sensor_times(dataset, "cam0"), sensor_times(dataset, "cam1"))[:max_frames]
    times, _, _, valid, _ = evaluate_euroc.read_estimates(path)
    result = {
        "run": directory.name,
        "trajectory": name,
        "run_completed": metrics["run_completed"],
        "cam0_coverage": metrics["complete"],
        "stereo_coverage": bool(np.array_equal(times, pairs) and valid.all()),
        "stereo_pairs": len(pairs),
        "output_frames": metrics["output_frames"],
        "truth_covered_frames": metrics["truth_covered_frames"],
        "ate_cm": 100 * metrics["ate_se3_m"]["rmse"],
        "translation_rpe_1s_cm": 100 * metrics["translation_rpe_m"]["rmse"],
        "rotation_rpe_1s_deg": metrics["rotation_rpe_deg"]["rmse"],
        "original_evaluator_passed": metrics["passed"],
    }
    if metrics["run_completed"] and (directory / "vislam.csv").is_file():
        result["inertial"] = inertial_summary(dataset, directory, frontend or online)
        if (directory / "vislam_timing.csv").exists():
            result["handoff"] = handoff_summary(directory, times)
    return result


def accuracy_checks(visual, vi):
    """Strict position ATE checks for full stereo runs, with no margin."""
    if "inertial" in visual or "inertial" not in vi:
        raise ValueError("Expected a visual baseline followed by a VI run")
    inertial = vi["inertial"]
    common = inertial.get("common_body", {})
    return {
        "full_stereo": all(r["run_completed"] and r["stereo_coverage"]
                           for r in (visual, vi)),
        "continuous_imu": (inertial.get("segments") == 1 and
                           inertial.get("packet_gaps") == 0),
        "vi_ate_le_visual": vi["ate_cm"] <= visual["ate_cm"],
        "imu_ate_le_vi_same_times": ("imu_minus_vi_cm" in common and
                                     common["imu_minus_vi_cm"] <= 0),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--online", action="store_true",
                        help="Score first-published camera odometry (--record-online-odometry)")
    source.add_argument("--frontend", action="store_true",
                        help="Score the snapshot before final loop processing")
    parser.add_argument("--max-frames", type=int,
                        help="Match an explicit --max-frames input prefix")
    parser.add_argument("--require-parity", action="store_true",
                        help="Check full runs against the first visual run, including "
                             "common-time IMU vs VI. Exit 1 on any regression.")
    args = parser.parse_args()
    if args.require_parity and (len(args.runs) < 2 or args.max_frames is not None):
        parser.error("--require-parity requires a full visual run and at least one full VI run")
    results = [compare(args.dataset, d, args.frontend, args.max_frames, args.online)
               for d in args.runs]
    passed = True
    if args.require_parity:
        for vi in results[1:]:
            vi["accuracy_checks"] = accuracy_checks(results[0], vi)
            passed &= all(vi["accuracy_checks"].values())
    print(json.dumps(results, indent=2, allow_nan=False))
    if not passed:
        raise SystemExit(1)
