#!/usr/bin/env python3
"""Check KB4 stereo consistency before replay, without using poses or truth.

Fit a small cam1 rotation to disjoint spatial tiles from the first image pair.
Only --output-mav0 writes an experimental, separately named input. The source
calibration is never changed. A rotation can absorb lens or timing errors, so
this check cannot replace an independent rig calibration.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import yaml


def unproject(sensor, pixel):
    fx, fy, cx, cy = sensor["intrinsics"]
    x, y = ((np.asarray(pixel, dtype=float) - (cx, cy)) / (fx, fy)).T
    r = np.hypot(x, y)
    theta = r.copy()
    a, b, c, d = sensor["distortion_coefficients"]
    # Invert KB4 on the sphere. A pinhole-normalized ray flips for theta > pi/2.
    for _ in range(10):
        t = theta * theta
        error = theta * (1 + t*(a + t*(b + t*(c + t*d)))) - r
        slope = 1 + t*(3*a + t*(5*b + t*(7*c + 9*t*d)))
        if np.any(slope <= 0):
            raise ValueError("Non-monotone KB4 calibration in matched pixels")
        theta -= error / slope
    if np.any(~np.isfinite(theta)) or np.any(theta >= np.pi) or np.any(abs(error) > 1.e-6):
        raise ValueError("Invalid KB4 bearing")
    f = np.sin(theta) / np.maximum(r, 1.e-12)
    return np.column_stack((f*x, f*y, np.cos(theta)))


def fit(left, right, bc0, bc1, tiles, focal):
    """Fit R_10 with both optical centres fixed in the IMU frame."""
    right_from_left = np.linalg.inv(bc1) @ bc0
    x = left @ right_from_left[:3, :3].T
    t = right_from_left[:3, 3]
    normal = np.cross(x, t)
    norms = np.linalg.norm(normal, axis=1)
    valid = norms > 1.e-5
    x, right, tiles = x[valid], right[valid], tiles[valid]
    normal = normal[valid] / norms[valid, None]
    check = (tiles % 6 + tiles // 6) % 2 == 1
    train = ~check
    result = dict(accepted=False, fit=int(train.sum()), check=int(check.sum()),
                  fit_tiles=len(set(tiles[train])), check_tiles=len(set(tiles[check])))
    if min(result["fit"], result["check"]) < 40 or min(
            result["fit_tiles"], result["check_tiles"]) < 5:
        return dict(result, reason="insufficient_spread"), bc1

    def errors(vector, mask):
        # A small rotation of cam1 changes both R_10 and t_10. Rotate the
        # right bearing back, keeping the original epipolar plane fixed.
        measured = right[mask] @ Rotation.from_rotvec(vector).as_matrix()
        return np.sum(normal[mask] * measured, axis=1) * focal

    def objective(vector):
        return np.r_[errors(vector, train), vector / .008]

    solve = least_squares(objective, np.zeros(3), loss="soft_l1", f_scale=.45)
    delta = Rotation.from_rotvec(solve.x).as_matrix()
    before = np.abs(errors(np.zeros(3), check))
    after = np.abs(errors(solve.x, check))
    angular = np.linalg.svd(np.cross(normal[train], right[train]), compute_uv=False)
    # Reject small, poorly conditioned baselines and a fit dominated by
    # points that would triangulate behind a camera.
    a, b = x[check], right[check] @ delta
    dot = np.sum(a*b, axis=1)
    depth = (dot * (b @ t) - a @ t) / np.maximum(1. - dot**2, 1.e-12)
    visible = (depth > .1) & (depth < 65.) & (dot*depth + b @ t > 0.)
    result.update(rotation_vector_rad=solve.x.tolist(),
                  correction_deg=float(np.degrees(np.linalg.norm(solve.x))),
                  median_before_px=float(np.median(before)),
                  median_after_px=float(np.median(after)),
                  support=float(np.mean(after < 1.)),
                  front_support=float(np.mean(visible & (after < 1.))),
                  conditioning=float(angular[-1] / max(1.e-10, angular[0])))
    checks = [
        (solve.success and result["conditioning"] > .1, "poor_conditioning"),
        (result["correction_deg"] <= 1.5, "large_correction"),
        (result["median_before_px"] >= 1., "no_large_error"),
        (result["median_after_px"] < min(.5, .4*result["median_before_px"]),
         "weak_improvement"),
        (result["support"] >= .75 and result["front_support"] >= .6, "low_support"),
    ]
    for passed, reason in checks:
        if not passed:
            return dict(result, reason=reason), bc1
    corrected = bc1.copy()
    corrected[:3, :3] = bc1[:3, :3] @ delta.T
    return dict(result, accepted=True, reason="verified"), corrected


def rows(path):
    with path.open() as stream:
        for row in csv.reader(stream):
            if row and not row[0].startswith("#"):
                yield row


def check_motion(dataset, sensors, stamps):
    capture = dataset / "cam1/capture.csv"
    if capture.exists():
        pair, right = map(int, next(rows(capture)))
        if pair != stamps[0]:
            raise ValueError("First capture does not match cam0")
        stamps = [pair, right]
    centers = [stamp + round(s.get("time_offset", 0.) * 1.e9)
               for s, stamp in zip(sensors, stamps)]
    if abs(centers[0] - centers[1]) > 2_000_000:
        raise ValueError("Camera centre times differ by over 2 ms")
    limits = [center + round((y - s["intrinsics"][3])*s.get("row_delay", 0.)*1.e9)
              for s, center in zip(sensors, centers) for y in (0, s["resolution"][1]-1)]
    first, last = min(limits), max(limits)
    samples = []
    for row in rows(dataset/"imu0/data.csv"):
        stamp = int(row[0])
        if stamp <= first:
            samples.clear()
        samples.append((stamp, np.linalg.norm(np.array(row[1:4], dtype=float))))
        if stamp >= last:
            break
    times = np.array([s[0] for s in samples], dtype=np.int64)
    if (not len(times) or times[0] > first or times[-1] < last or
            np.any(np.diff(times) <= 0) or np.any(np.diff(times) > 20_000_000)):
        raise ValueError("Incomplete IMU coverage of first readout")
    rate = float(np.max([s[1] for s in samples]))
    if not rate < .2:
        raise ValueError("First pair is rotating too quickly for this diagnostic")
    return rate


def diagnose(dataset):
    cameras = [dataset / cam for cam in ("cam0", "cam1")]
    sensors = [yaml.safe_load((cam/"sensor.yaml").read_text()) for cam in cameras]
    if any(s["distortion_model"] not in ("equidistant", "kb4") for s in sensors):
        raise ValueError("Expected paired KB4 cameras")
    bc = [np.array(s["T_BS"]["data"], dtype=float).reshape((4, 4)) for s in sensors]
    for transform in bc:
        r = transform[:3, :3]
        if (not np.all(np.isfinite(transform)) or not np.allclose(r.T @ r, np.eye(3), atol=1.e-5)
                or np.linalg.det(r) < 0 or not np.allclose(transform[3], [0, 0, 0, 1])):
            raise ValueError("Invalid T_BS")
    pairs = [next(rows(cam/"data.csv")) for cam in cameras]
    rate = check_motion(dataset, sensors, [int(pair[0]) for pair in pairs])
    images = [cv2.imread(str(cam/"data"/pair[1]), cv2.IMREAD_GRAYSCALE)
              for cam, pair in zip(cameras, pairs)]
    if (any(img is None or list(img.shape[::-1]) != s["resolution"]
            for img, s in zip(images, sensors)) or images[0].shape != images[1].shape):
        raise ValueError("Missing or mismatched first images")
    masks = []
    for i, image in enumerate(images):
        path = dataset / f"mask{i}.png"
        mask = cv2.imread(str(path), 0) if path.exists() else np.full_like(image, 255)
        if mask is None or mask.shape != image.shape:
            raise ValueError(f"Invalid camera mask {path}")
        masks.append(mask)
    left, right = images
    p = cv2.goodFeaturesToTrack(left, 1100, .002, 8, mask=masks[0], blockSize=5)
    if p is None or len(p) < 80:
        return dict(accepted=False, reason="few_corners"), bc[1]
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .001)
    p = cv2.cornerSubPix(left, p.reshape(-1, 2), (4, 4), (-1, -1), criteria)
    options = dict(winSize=(21, 21), maxLevel=3, criteria=criteria)
    q, forward, err = cv2.calcOpticalFlowPyrLK(left, right, p, None, **options)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(right, left, q, None, **options)
    good = (forward.ravel() > 0) & (reverse.ravel() > 0)
    good &= (err.ravel() < 20.) & (np.linalg.norm(back-p, axis=1) < .5)
    h, w = left.shape
    for pixel, mask in zip((p, q), masks):
        x, y = np.rint(pixel).astype(int).T
        good &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
        good &= mask[y.clip(0, h-1), x.clip(0, w-1)] > 0
    p, q = p[good], q[good]
    tiles = (p[:, 0]*6/w).astype(int) + 6*(p[:, 1]*4/h).astype(int)
    result, corrected = fit(unproject(sensors[0], p), unproject(sensors[1], q),
                            bc[0], bc[1], tiles, np.mean(sensors[1]["intrinsics"][:2]))
    result.update(matches=len(p), max_gyro_rad_s=rate, original_T_BC1=bc[1].tolist(),
                  checked_T_BC1=corrected.tolist())
    return result, corrected


def export(source, dest, report, corrected):
    """Copy metadata and reference source images. Never edit an existing tree."""
    if not report["accepted"]:
        raise ValueError("No verified correction")
    if source.resolve() in dest.resolve().parents:
        raise ValueError("Use an independent output directory")
    dest.mkdir(parents=True, exist_ok=False)
    for cam in ("cam0", "cam1"):
        out = dest/cam
        out.mkdir()
        (out/"data").symlink_to((source/cam/"data").resolve(), target_is_directory=True)
        for file in ("sensor.yaml", "data.csv", "capture.csv", "exposure.csv"):
            if (source/cam/file).is_file():
                shutil.copyfile(source/cam/file, out/file)
    for name in ("imu0", "state_groundtruth_estimate0", "mask0.png", "mask1.png"):
        if (source/name).exists():
            (dest/name).symlink_to((source/name).resolve(), target_is_directory=(source/name).is_dir())
    config = dest/"cam1/sensor.yaml"
    sensor = yaml.safe_load(config.read_text())
    sensor["T_BS"]["data"] = corrected.ravel().tolist()
    config.write_text(yaml.safe_dump(sensor, default_flow_style=None, width=1000, sort_keys=False))
    (dest/"stereo_check.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mav0", type=Path)
    parser.add_argument("--output-mav0", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    report, corrected = diagnose(args.mav0)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.output_mav0:
        export(args.mav0, args.output_mav0, report, corrected)
