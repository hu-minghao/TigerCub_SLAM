#!/usr/bin/env python3
"""Offline fixed-scale position scores on shared VI exposures against a TUM RTK record."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from evaluate_euroc import trajectory_alignment


def check_times(t, source):
    if len(t) < 2 or (np.diff(t) <= 0).any():
        raise ValueError(f"Too few poses or unordered timestamps in {source}")


def read_reference(path):
    if path.is_dir():
        path = path / "rtk_trj.txt"
    times, xyz = [], []
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split("#", 1)[0].split()
            if not fields:
                continue
            if len(fields) not in (4, 8):
                raise ValueError(f"Expected seconds x y z [qx qy qz qw] in {path}")
            try:
                timestamp = round(Decimal(fields[0]) * 1_000_000_000)
            except (InvalidOperation, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid time at {path}:{number}") from exc
            if not 0 <= timestamp < 2**63:
                raise ValueError(f"Timestamp outside int64 nanoseconds at {path}:{number}")
            times.append(timestamp)
            xyz.append([float(v) for v in fields[1:4]])
    times, xyz = np.asarray(times, dtype=np.int64), np.asarray(xyz)
    check_times(times, path)
    if not np.isfinite(xyz).all():
        raise ValueError(f"Invalid positions in {path}")
    return times, xyz


def interpolate(t, xyz, target, gap_ns):
    """No extrapolation. Keep an exact match on either side of a recording gap."""
    right = np.clip(np.searchsorted(t, target), 1, len(t) - 1)
    before, after = t[right - 1], t[right]
    valid = ((target >= before) & (target <= after) &
             ((after - before <= gap_ns) | (target == after) | (target == before)))
    f = ((target - before) / (after - before))[:, None]
    return valid, xyz[right - 1] + f * (xyz[right] - xyz[right - 1])


def positions(rows, prefix, lever, imu=False):
    cols = ["p" + k if imu else prefix + "t" + k for k in "xyz"]
    xyz = np.array([[float(r[k]) for k in cols] for r in rows])
    if np.any(lever):
        # The offset is specified in body axes, not world axes.
        q = np.array([[float(r[prefix + "q" + k]) for k in "xyzw"] for r in rows])
        xyz += Rotation.from_quat(q).apply(lever)
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite estimated position")
    return xyz


def read_csv(path):
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r.get("valid", "1") == "1"]
    times = np.array([int(r["timestamp_ns"]) for r in rows], dtype=np.int64)
    check_times(times, path)
    return times, rows


def measure(t, xyz, truth):
    """Register the two origins and axes once for all metrics. No scale correction."""
    if len(t) < 3:
        raise ValueError("Insufficient common time support")
    aligned, _ = trajectory_alignment(xyz, truth, False)
    try:
        _, diagnostic = trajectory_alignment(xyz, truth, True)
    except ValueError:
        # Scale is unobservable at rest. This does not invalidate metric ATE.
        diagnostic = None
    delta = aligned - truth
    error = np.linalg.norm(delta, axis=1)

    def rms(a):
        return float(np.sqrt(np.sum(a * a) / len(a)))

    # Position-only reference. Compare displacement vectors in the fitted
    # frame, without pretending the RTK heading is a calibrated IMU attitude.
    target = t + 2_000_000_000
    right = np.clip(np.searchsorted(t, target), 1, len(t) - 1)
    j = right - (np.abs(t[right - 1] - target) < np.abs(t[right] - target))
    mask = np.abs(t[j] - target) <= 40_000_000
    stats = dict(samples=len(t), ate_m=rms(delta), xy_m=rms(delta[:, :2]),
                 z_m=rms(delta[:, 2]), p95_m=float(np.percentile(error, 95)),
                 end_m=float(error[-1]), diagnostic_scale=diagnostic,
                 pairs_2s=int(mask.sum()), displacement_2s_m=(
                     rms((delta[j] - delta)[mask]) if mask.any() else None))
    return stats, aligned


def load_run(root, lever, camera_clock):
    t, rows = read_csv(root / "online_poses.csv")
    streams = {"odom": (t, positions(rows, "odom_from_body_", lever))}
    if "map_from_body_tx" in rows[0]:
        streams["local"] = (t, positions(rows, "map_from_body_", lever))
    for name, file, prefix in (("pre_loop", "metric_loop_raw", "odom_from_body_"),
                               ("global", "online_vi_global", ""),
                               ("live_map", "live_vi_map", ""),
                               ("pre_batch", "pre_batch_imu", ""),
                               ("terminal", "trajectory_imu", "")):
        path = root / (file + ".csv")
        if path.exists():
            times, poses = read_csv(path)
            streams[name] = times, positions(poses, prefix, lever)
    if camera_clock:
        offset = np.zeros_like(t)
    else:
        times, states = read_csv(root / "vislam.csv")
        if not np.isin(t, times).all():
            raise ValueError(f"Missing per-exposure td in {root}. Use --camera-clock for raw images.")
        values = np.array([int(r["offset_ns"]) for r in states], dtype=np.int64)
        offset = values[np.searchsorted(times, t)]
    check_times(t + offset, root)
    return streams, offset


def compare(reference, runs, *, lever=(0., 0., 0.), max_gap_ms=150.,
            reference_offset_s=0., camera_clock=False):
    if not np.isfinite([*lever, max_gap_ms, reference_offset_s]).all() or max_gap_ms <= 0:
        raise ValueError("Invalid timing or antenna parameters")
    rt, truth = read_reference(reference)
    gap = round(max_gap_ms * 1.e6)
    dt = round(reference_offset_s * 1.e9)
    common = None
    loaded = {}
    for p in runs:
        if p.name in loaded:
            raise ValueError("Run directory names must be distinct")
        streams, offset = load_run(p, lever, camera_clock)
        t = streams["odom"][0]
        valid, _ = interpolate(rt, truth, t + offset + dt, gap)
        for stamps, _ in streams.values():
            valid &= np.isin(t, stamps)
        common = t[valid] if common is None else np.intersect1d(common, t[valid])
        loaded[p.name] = (p, streams, offset)
    if common is None or len(common) < 3:
        raise ValueError("No common RTK-supported exposures")
    report = dict(reference=str(reference), reference_rows=len(rt),
                  reference_gaps=int((np.diff(rt) > gap).sum()),
                  reference_span_s=float((rt[-1] - rt[0]) * 1.e-9),
                  reference_max_gap_s=float(np.max(np.diff(rt)) * 1.e-9),
                  max_gap_ms=max_gap_ms, reference_offset_s=reference_offset_s,
                  lever_imu_m=list(lever), camera_clock=camera_clock,
                  shared_samples=len(common), alignment="SE3", runs={})
    tracks = {}
    for name, (p, streams, offsets) in loaded.items():
        t = streams["odom"][0]
        td = offsets[np.searchsorted(t, common)]
        sensor_time = common + td
        _, ref = interpolate(rt, truth, sensor_time + dt, gap)
        scores = report["runs"][name] = dict(online_count=len(t),
            td_range_ms=[float(td.min() * 1.e-6), float(td.max() * 1.e-6)])
        metadata = p / "run.json"
        if metadata.exists():
            run = json.loads(metadata.read_text())
            for key in ("frames", "completed", "loop_model", "metric_loop_verified",
                        "metric_loop_accepted", "vi_final_policy", "vi_final_executed",
                        "vi_final_ground_height_m", "vi_revisits", "mono_map_matching",
                        "spatial_keyframes"):
                if key in run:
                    scores[key] = run[key]
        tracks[name] = dict(timestamp_ns=common, sensor_ns=sensor_time, rtk=ref)
        for method, (stamps, xyz) in streams.items():
            x = xyz[np.searchsorted(stamps, common)]
            scores[method], tracks[name][method] = measure(sensor_time, x, ref)
        if "terminal" in streams and scores.get("vi_final_executed"):
            final = scores["terminal"]["ate_m"]
            if "pre_batch" in streams:
                scores["batch_delta_m"] = final - scores["pre_batch"]["ate_m"]
            # Two similar errors against RTK need not imply similar paths.
            # Align the published and final positions directly, on the same
            # exposures. The prior rigid registrations do not change this fit.
            terminal = tracks[name]["terminal"]
            for method in ("global", "odom"):
                if method not in streams:
                    continue
                aligned, _ = trajectory_alignment(tracks[name][method], terminal, False)
                residual = aligned - terminal
                scores[method]["ate_minus_terminal_m"] = scores[method]["ate_m"] - final
                scores[method]["terminal_se3_rmse_m"] = float(
                    np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
        imu = p / "imu_odometry.csv"
        if imu.exists():
            # Score actual packets on their own clock. Do not resample 100 Hz
            # motion to the camera frequency or add the camera offset twice.
            ti, packets = read_csv(imu)
            xi = positions(packets, "", lever, imu=True)
            valid, actual = interpolate(rt, truth, ti + dt, gap)
            valid &= (ti >= sensor_time[0]) & (ti <= sensor_time[-1])
            if valid.sum() >= 3:
                scores["imu"], _ = measure(ti[valid], xi[valid], actual[valid])
    return report, tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rtk", type=Path, help="TUM file or directory containing rtk_trj.txt")
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--max-gap-ms", type=float, default=150.)
    parser.add_argument("--lever-imu-m", nargs=3, type=float, default=(0., 0., 0.),
                        help="IMU-to-antenna vector in IMU axes, metres")
    parser.add_argument("--reference-offset-s", type=float, default=0.,
                        help="Query RTK at sensor time plus this correction in seconds")
    parser.add_argument("--camera-clock", action="store_true",
                        help="Use image timestamps verbatim, ignoring the estimated camera-IMU td")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    try:
        report, _ = compare(args.rtk, args.runs, lever=args.lever_imu_m,
                            max_gap_ms=args.max_gap_ms, reference_offset_s=args.reference_offset_s,
                            camera_clock=args.camera_clock)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.json:
        args.json.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
