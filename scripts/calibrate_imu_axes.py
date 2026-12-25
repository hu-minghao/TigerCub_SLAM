#!/usr/bin/env python3
"""Estimate OpenVINS R_IMUtoGYRO given a calibrated camera and independent visual poses."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import evaluate_euroc as euroc


def intervals(times, body, imu_times, rates):
    """Disjoint visual rotations and trapezoidal samples on the IMU clock."""
    if (np.any(np.diff(times) <= 0) or np.any(np.diff(imu_times) <= 0)
            or len(imu_times) < 2 or not np.isfinite(rates).all()):
        raise ValueError("Invalid sensor samples")
    steps, measurements = [], []
    begin = 0
    while begin < len(times):
        end = np.searchsorted(times, times[begin] + 249_000_000)
        if end >= len(times):
            break
        a, b = times[begin], times[end]
        visual = body[begin].T @ body[end]
        begin = end
        if a < imu_times[0] or b > imu_times[-1] or b - a > 300_000_000:
            continue
        i = np.searchsorted(imu_times, a, side="right") - 1
        j = np.searchsorted(imu_times, b)
        stamps = imu_times[i:j + 1] - a
        if np.diff(stamps).max() > 20_000_000:
            continue
        knots = np.r_[0, stamps[1:-1], b - a]
        omega = np.column_stack([np.interp(knots, stamps, w) for w in rates[i:j + 1].T])
        steps.append(np.c_[.5 * (omega[:-1] + omega[1:]), np.diff(knots) * 1e-9])
        measurements.append(visual)
    if len(steps) < 30:
        raise ValueError("Need at least 30 complete rotation intervals")
    data = np.zeros((len(steps), max(map(len, steps)), 4))
    for index, step in enumerate(steps):
        data[index, :len(step)] = step
    return np.array(measurements), data


def solve(visual, data, nominal=np.eye(3)):
    """Fix the camera/accelerometer axes and time offset. Estimate gyro axes and bias."""
    # Keep entire blocks out of fitting. A single-axis sweep cannot
    # determine rotation about that same axis, even with many frames.
    test = np.arange(len(data)) // 5 % 4 == 1
    duration = data[:, :, 3].sum(axis=1)
    velocity = Rotation.from_matrix(visual).as_rotvec() / duration[:, None]
    for subset in (test, ~test):
        centered = velocity[subset] - velocity[subset].mean(axis=0)
        excitation = np.linalg.svd(centered, compute_uv=False) / np.sqrt(len(centered))
        if excitation[1] < .03:
            raise ValueError("Too little multi-axis rotation to separate bias and mounting")

    def error(x, subset):
        chunk = data[subset]
        delta = (chunk[:, :, :3] - x[:3]) * chunk[:, :, 3:]
        rotations = Rotation.from_rotvec(delta.reshape(-1, 3)).as_matrix().reshape(
            len(chunk), -1, 3, 3)
        gyro = np.eye(3)
        for step in rotations.swapaxes(0, 1):
            gyro = gyro @ step
        mount = Rotation.from_rotvec(x[3:]).as_matrix() @ nominal
        residual = gyro.transpose(0, 2, 1) @ mount @ visual[subset] @ mount.T
        return Rotation.from_matrix(residual).as_rotvec()

    def fit(fun, start):
        result = least_squares(fun, start, loss="soft_l1", f_scale=.002)
        if not result.success:
            raise ValueError("Gyro alignment did not converge")
        return result.x

    initial = fit(lambda bg: error(np.r_[bg, np.zeros(3)], ~test).ravel(), np.zeros(3))
    fixed = np.r_[initial, np.zeros(3)]
    solution = fit(lambda x: error(x, ~test).ravel(), fixed)
    mount = Rotation.from_rotvec(solution[3:]).as_matrix() @ nominal
    before, after = [np.linalg.norm(error(x, test), axis=1) for x in (fixed, solution)]
    # A lower training objective alone cannot justify changing calibration.
    improved = (np.median(before) - np.median(after) > max(1e-6, .05 * np.median(before))
                and np.percentile(after, 95) <= np.percentile(before, 95))
    return dict(intervals=len(data), held_out=int(test.sum()), accepted=bool(improved),
                R_IMUtoGYRO=mount.tolist(), gyro_bias_raw_rad_s=solution[:3].tolist(),
                correction_deg=float(np.rad2deg(np.linalg.norm(solution[3:]))),
                median_before_mrad=float(1000 * np.median(before)),
                median_after_mrad=float(1000 * np.median(after)),
                p95_before_mrad=float(1000 * np.percentile(before, 95)),
                p95_after_mrad=float(1000 * np.percentile(after, 95)))


def calibrate(dataset, run, offset_s):
    import yaml
    info = json.loads((run / "run.json").read_text())
    if not info["completed"] or info.get("online_vislam") or info.get("inertial_ba"):
        raise ValueError("Use a completed pure visual run to avoid circular calibration")
    settings = yaml.safe_load((dataset / "imu0/sensor.yaml").read_text())
    matrix = settings.get("R_IMUtoGYRO", np.eye(3))
    nominal = np.asarray(matrix["data"] if isinstance(matrix, dict) else matrix,
                         dtype=float).reshape(3, 3)
    if not np.allclose(nominal.T @ nominal, np.eye(3), atol=1e-5) or np.linalg.det(nominal) < 0:
        raise ValueError("Invalid nominal R_IMUtoGYRO")
    if not np.allclose(euroc.read_calibration(dataset / "imu0/sensor.yaml"), np.eye(4)):
        raise ValueError("Expected IMU-origin body coordinates")
    bc = euroc.read_calibration(dataset / "cam0/sensor.yaml")[:3, :3]
    stamps, _, camera, valid, _ = euroc.read_estimates(run / "trajectory.csv")
    times = stamps[valid] + round(offset_s * 1e9)
    body = camera[valid] @ bc.T
    with (dataset / "imu0/data.csv").open() as stream:
        rows = [row for row in csv.reader(stream) if row and not row[0].startswith("#")]
    imu_times = np.array([int(row[0]) for row in rows], dtype=np.int64)
    rates = np.array([row[1:4] for row in rows], dtype=float)
    return solve(*intervals(times, body, imu_times, rates), nominal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("visual_run", type=Path)
    parser.add_argument("--offset-s", type=float, default=0., help="t_imu - t_cam")
    args = parser.parse_args()
    print(json.dumps(calibrate(args.dataset, args.visual_run, args.offset_s),
                     indent=2, allow_nan=False))
