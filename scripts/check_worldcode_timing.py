#!/usr/bin/env python3
"""Diagnose camera/gyro timing and rotational extrinsics without using ground truth.

The fit is a consistency check. The visual poses can already include IMU
constraints. Do not treat this as independent rig calibration.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from evaluate_euroc import read_calibration


def fit(t, camera, usable, imu_t, gyro, body_from_camera):
    """Seconds from a common epoch. Camera rotations are world_from_cam0."""
    dt = np.diff(imu_t)
    if (len(dt) < 2 or np.any(dt <= 0) or np.any(np.diff(t) <= 0)
            or not np.isfinite(gyro).all()):
        raise ValueError("Expected ordered timestamps and finite IMU samples")
    # Use a single interpolation curve for the short relative rotations.
    increments = Rotation.from_rotvec(.5 * (gyro[1:] + gyro[:-1]) * dt[:, None])
    current = Rotation.identity()
    quaternions = [current.as_quat()]
    for increment in increments:
        current = current * increment
        quaternions.append(current.as_quat())
    integrated = Slerp(imu_t, Rotation.from_quat(quaternions))
    span = .04
    start, end = t[:-2], t[2:]
    visual = camera[:-2].inv() * camera[2:]
    # Require the entire offset search interval to have uninterrupted IMU data.
    gaps = np.r_[0, np.cumsum(dt > .02)]
    lo = (np.searchsorted(imu_t, start - span, side="right") - 1).clip(0)
    hi = np.searchsorted(imu_t, end + span).clip(max=len(imu_t)-1)
    keep = (usable[:-2] & usable[1:-1] & usable[2:] &
            (start >= imu_t[0] + span) & (end <= imu_t[-1] - span) &
            (gaps[hi] == gaps[lo]) & (end - start < .16) &
            (visual.magnitude() > .02))
    if keep.sum() < 20:
        raise ValueError("Too few moving, well-tracked exposure pairs")
    start, end, visual = start[keep], end[keep], visual[keep]

    def residual(x):
        bc = Rotation.from_rotvec(x[1:]) * body_from_camera
        predicted = bc * visual * bc.inv()
        inertial = integrated(start + x[0]).inv() * integrated(end + x[0])
        return (predicted.inv() * inertial).as_rotvec().ravel()

    bounds = np.array([span, .08, .08, .08])
    result = least_squares(residual, np.zeros(4), loss="soft_l1", f_scale=.003,
                           bounds=(-bounds, bounds))
    singular = np.linalg.svd(result.jac, compute_uv=False)
    if (not result.success or result.active_mask.any() or
            singular[-1] <= 1.e-4 * singular[0]):
        raise ValueError("Insufficient excitation or fit at a search boundary")

    def median(x):
        return float(np.rad2deg(np.median(np.linalg.norm(residual(x).reshape(-1, 3), axis=1))))

    return dict(pairs=int(keep.sum()), imu_minus_camera_ms=1000 * result.x[0],
                body_rotation_correction_deg=np.rad2deg(result.x[1:]).tolist(),
                median_zero_deg=median(np.zeros(4)),
                median_time_only_deg=median([result.x[0], 0, 0, 0]),
                median_joint_deg=median(result.x))


def check(dataset, run):
    with (run / "progress.csv").open() as f:
        rows = list(csv.DictReader(f))
    ts = np.array([int(r["timestamp_ns"]) for r in rows], dtype=np.int64)
    camera = Rotation.from_quat([[float(r[k]) for k in ("qx", "qy", "qz", "qw")]
                                 for r in rows])
    usable = np.array([r["status"] == "tracking" and r["valid"] == "1"
                       and int(r["observations"]) >= 40 for r in rows])
    path = dataset / "imu0/data.csv"
    imu = np.loadtxt(path, delimiter=",", usecols=0, dtype=np.int64)
    gyro = np.loadtxt(path, delimiter=",", usecols=(1, 2, 3))
    bc = read_calibration(dataset / "cam0/sensor.yaml")
    return fit((ts-ts[0])*1.e-9, camera, usable, (imu-ts[0])*1.e-9,
               gyro, Rotation.from_matrix(bc[:3, :3]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.dataset, args.run), indent=2, allow_nan=False))
