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


def body_errors(dataset, stamps, positions, rotations, segment):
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
    if len(set(segment)) == 1:
        aligned, _ = evaluate_euroc.trajectory_alignment(positions, truth, False)
        errors = np.linalg.norm(aligned - truth, axis=1)
        result["ate_cm"] = 100 * evaluate_euroc.summarize(errors)["rmse"]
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
            supported_baseline_frames=len(supported),
            max_baseline_age_frames=max(
                (int(s["frame_ids"].split()[-1][1:]) - int(s["protected_id"])
                 for s in supported), default=0))
    if initialized is None:
        return summary
    summary.update(offset_ns=int(initialized["offset_ns"]),
                   scale=float(initialized["metric_scale"]))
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
    intervals = np.diff(stamps)[np.diff(segment) == 0]
    values = np.array([[float(s[k]) for k in ("px", "py", "pz", "qx", "qy", "qz", "qw")]
                       for s in odometry])
    if (not np.isfinite(values).all() or
            not np.allclose(np.linalg.norm(values[:, 3:], axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid IMU pose")
    rotations = evaluate_euroc.matrix(Rotation.from_quat(values[:, 3:]))
    summary.update(imu_samples=len(stamps), segments=len(set(segment)),
                   imu_median_hz=1e9 / float(np.median(intervals)) if len(intervals) else None,
                   max_prediction_age_ms=float((stamps - updates).max()) * 1e-6,
                   odometry=body_errors(dataset, stamps, values[:, :3], rotations, segment))
    return summary


def compare(dataset, directory, frontend, max_frames=None):
    name = "frontend_finished.csv" if frontend else "trajectory.csv"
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
        result["inertial"] = inertial_summary(dataset, directory, frontend)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--frontend", action="store_true",
                        help="Score the snapshot before final loop processing")
    parser.add_argument("--max-frames", type=int,
                        help="Match an explicit --max-frames input prefix")
    args = parser.parse_args()
    print(json.dumps([compare(args.dataset, d, args.frontend, args.max_frames) for d in args.runs],
                     indent=2, allow_nan=False))
