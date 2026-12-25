#!/usr/bin/env python3
"""Compare a committed relative IMU pose and its local joint covariance to EuRoC."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import evaluate_euroc as euroc


def right_error(r_est, t_est, r_ref, t_ref):
    """Log(T_est^-1 T_ref), ordered [rho, phi] at the second IMU pose."""
    inverse = r_est.T
    t = inverse @ (t_ref - t_est)
    phi = Rotation.from_matrix(inverse @ r_ref).as_rotvec()
    theta = np.linalg.norm(phi)
    # Inverse left Jacobian converts the SE(3) translation to log coordinates.
    c = (1 / 12 + theta**2 / 720 if theta < 1e-4 else
         (1 - .5 * theta / np.tan(.5 * theta)) / theta**2)
    cross = np.cross(phi, t)
    return np.r_[t - .5 * cross + c * np.cross(phi, cross), phi]


def summarize(samples):
    if not samples:
        return {"pairs": 0}
    delta, predicted, squared = np.array(samples).T
    return dict(pairs=len(samples), rms_error=float(np.sqrt(np.mean(delta**2))),
                rms_predicted=float(np.sqrt(np.mean(predicted**2))),
                normalized_squared_mean=float(np.mean(squared)),
                normalized_squared_median=float(np.median(squared)),
                normalized_squared_p95=float(np.percentile(squared, 95)))


def evaluate(dataset, run):
    for sensor in ("imu0", "state_groundtruth_estimate0"):
        transform = euroc.read_calibration(dataset / sensor / "sensor.yaml")
        if not np.allclose(transform, np.eye(4), atol=1e-8, rtol=0):
            raise ValueError(f"{sensor} frame differs from the EuRoC body frame")
    with (run / "vi_relative_covariance.csv").open() as stream:
        reports = list(csv.DictReader(stream))
    if not reports:
        raise ValueError("No joint VI solves with relative covariance")
    if any(None in row.values() or row["valid"] not in ("0", "1") for row in reports):
        raise ValueError("Incomplete relative covariance log")
    valid = [row for row in reports if row["valid"] == "1"]
    if not valid:
        raise ValueError("All relative covariance estimates unavailable")
    # Both endpoints use the same clock variable from this joint solve.
    times = np.array([[int(row[k]) + int(row["offset_ns"]) for k in ("from_ns", "to_ns")]
                      for row in valid], dtype=np.int64)
    if (times[:, 0] >= times[:, 1]).any():
        raise ValueError("Unordered relative pose endpoints")
    stamps, indices = np.unique(times.ravel(), return_inverse=True)
    mask, positions, rotations = euroc.read_truth(dataset, stamps, body=True)
    segments = euroc.reference_segments(dataset, stamps)
    lookup = np.cumsum(mask) - 1
    groups = {}
    long_intervals = []
    nominal = np.median(times[:, 1] - times[:, 0])
    for row, (a, b) in zip(valid, indices.reshape(-1, 2)):
        if not (mask[a] and mask[b]) or segments[a] != segments[b]:
            continue
        i, j = lookup[a], lookup[b]
        r = rotations[i].T
        translation = np.array([float(row[k]) for k in ("tx", "ty", "tz")])
        q = np.array([float(row[k]) for k in ("qx", "qy", "qz", "qw")])
        if not np.isclose(np.linalg.norm(q), 1.) or not np.isfinite(translation).all():
            raise ValueError("Invalid relative pose")
        e = right_error(Rotation.from_quat(q).as_matrix(), translation,
                        r @ rotations[j], r @ (positions[j] - positions[i]))
        p = np.array([[float(row[f"p{min(k,l)}{max(k,l)}"]) for l in range(6)]
                      for k in range(6)])
        if not np.isfinite(p).all():
            raise ValueError("Non-finite covariance")
        key = f"segment_{row['segment']}"
        groups.setdefault(key, []).append((e, p))
        if stamps[b] - stamps[a] > 1.5 * nominal:
            long_intervals.append(dict(segment=int(row["segment"]), from_id=int(row["from_id"]),
                                       to_id=int(row["to_id"]), dt_s=float(stamps[b] - stamps[a]) * 1e-9,
                                       translation_error_m=float(np.linalg.norm(e[:3])),
                                       translation_rms_m=float(np.sqrt(np.trace(p[:3, :3]))),
                                       rotation_error_rad=float(np.linalg.norm(e[3:])),
                                       rotation_rms_rad=float(np.sqrt(np.trace(p[3:, 3:])))))
    if not groups:
        raise ValueError("No valid joint pose pairs with common ground truth")

    def metrics(pairs):
        result = {}
        for name, sl in (("translation_m", slice(3)), ("rotation_rad", slice(3, 6)),
                         ("joint", slice(6))):
            samples = []
            for e, p in pairs:
                # Use the marginal for each 3-D diagnostic. Only the 6-D
                # statistic uses the translation/rotation cross covariance.
                block = p[sl, sl]
                whitened = np.linalg.solve(np.linalg.cholesky(block), e[sl])
                samples.append((np.linalg.norm(e[sl]), np.sqrt(np.trace(block)),
                                whitened @ whitened))
            result[name] = summarize(samples)
        # A Euclidean norm of metres and radians has no physical meaning.
        del result["joint"]["rms_error"], result["joint"]["rms_predicted"]
        return result

    return dict(reports=len(reports), invalid=len(reports) - len(valid),
                outside_truth=len(valid) - sum(map(len, groups.values())),
                segments={name: metrics(pairs) for name, pairs in groups.items()},
                long_intervals=long_intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dataset, args.run), indent=2, allow_nan=False))
