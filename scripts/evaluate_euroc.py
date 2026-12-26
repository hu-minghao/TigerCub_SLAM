#!/usr/bin/env python3
"""Independent, metric-scale EuRoC trajectory acceptance (never used by SLAM)."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def matrix(rotation):
    return rotation.as_matrix() if hasattr(rotation, "as_matrix") else rotation.as_dcm()


def rotation_from_matrix(value):
    return Rotation.from_matrix(value) if hasattr(Rotation, "from_matrix") else Rotation.from_dcm(value)


def read_calibration(path):
    text = Path(path).read_text()
    start = text.index("[", text.index("T_BS:"))
    end = text.index("]", start)
    return np.fromstring(text[start + 1:end].replace(",", " "), sep=" ").reshape(4, 4)


def read_camera_times(dataset, camera="cam0"):
    with (dataset / camera / "data.csv").open() as stream:
        return np.array([int(row[0]) for row in csv.reader(stream)
                         if row and not row[0].startswith("#")], dtype=np.int64)


def selected_camera_times(camera, directory, metadata, max_frames=None):
    """Replay the rate limiter independently, including the final selected exposure."""
    if max_frames is not None and max_frames <= 0:
        raise ValueError("Maximum frame count must be positive")
    hz = metadata.get("image_rate_hz", 0)
    if not np.isfinite(hz) or hz < 0:
        raise ValueError("Invalid image rate")
    if not hz:
        return camera[:max_frames]
    if not len(camera) or np.any(np.diff(camera) <= 0):
        raise ValueError("Invalid camera timestamps")
    indices = [0]
    phase = np.longdouble(0)
    for i, delta in enumerate(np.diff(camera), 1):
        phase += np.longdouble(delta) * hz / 1_000_000_000
        if phase >= np.longdouble(".95"):
            indices.append(i)
            phase = 0 if phase >= np.longdouble("1.95") else phase - 1
    expected = camera[indices]
    with (directory / "image_selection.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    # A prefix run can be scored, but is incomplete unless explicitly requested.
    if len(rows) != metadata.get("frames") or len(rows) > len(indices):
        raise ValueError("Image selection length does not match run")
    for k, row in enumerate(rows):
        if (int(row["frame"]) != k or int(row["source_frame"]) != indices[k] or
                int(row["timestamp_ns"]) != expected[k]):
            raise ValueError(f"Incorrect input image at frame {k}")
    return expected[:max_frames]


def monocular_terminal_times(directory, times, anchor, start, second):
    """Add only measured startup poses accepted by the retrospective VI graph."""
    if not 0 <= anchor < start <= second < len(times):
        raise ValueError("Invalid monocular bootstrap interval")
    original = np.r_[times[anchor], times[start:]]
    log = directory / "startup_recovery.csv"
    if not log.exists():
        return original
    seen, added = set(), set()
    with log.open() as f:
        for row in csv.DictReader(f):
            i = int(row["frame"])
            before, after = float(row["initial_cost"]), float(row["final_cost"])
            if (i in seen or not 0 <= i < second or i == anchor or
                    int(row["timestamp_ns"]) != times[i] or
                    int(row["observations"]) < 30 or int(row["imu_edges"]) <= 0 or
                    int(row["pixels"]) < 30 or
                    not np.isfinite([before, after]).all() or not 0 <= after <= before):
                raise ValueError("Invalid startup VI evidence")
            seen.add(i)
            if row["status"] == "mono_backfilled" and i < start:
                added.add(i)
            elif row["status"] != "mono_verified" or i < start:
                raise ValueError("Unexpected startup frame status")
    for i in added:
        if i + 1 not in added and i + 1 not in (anchor, start):
            raise ValueError("Disconnected startup VI recovery")
    with (directory / "trajectory_imu.csv").open() as f:
        published = {int(row["timestamp_ns"]) for row in csv.DictReader(f)
                     if row.get("status") == "mono_backfilled" and row.get("valid") == "1"}
    if published != {int(times[i]) for i in added}:
        raise ValueError("Startup evidence and terminal trajectory differ")
    return np.sort(np.concatenate((original, times[sorted(added)])))


def read_estimates(path):
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    times = np.array([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
    positions = np.array([[float(row[k]) for k in ("tx", "ty", "tz")] for row in rows])
    quaternions = np.array([[float(row[k]) for k in ("qx", "qy", "qz", "qw")]
                            for row in rows])
    valid = np.array([row.get("valid", "1") == "1" for row in rows])
    statuses = [row.get("status", "unknown") for row in rows]
    if len(times) == 0 or not np.all(np.isfinite(positions)):
        raise ValueError("Empty trajectory or non-finite positions")
    if not np.all(np.isfinite(quaternions)) or not np.allclose(
            np.linalg.norm(quaternions, axis=1), 1, atol=1e-5):
        raise ValueError("Non-finite or non-unit trajectory quaternion")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Trajectory timestamps must be strictly increasing")
    tum_path = Path(path).with_suffix(".tum")
    if tum_path.exists():
        validate_tum(tum_path, times, positions, quaternions)
    return times, positions, matrix(Rotation.from_quat(quaternions)), valid, statuses


def validate_tum(path, times, positions, quaternions):
    stamps, values = [], []
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        words = line.split(" ")
        if len(words) != 8 or any(not word for word in words):
            raise ValueError("TUM export must contain exactly eight single-space-separated fields")
        seconds, nanos = words[0].split(".")
        if len(nanos) != 9:
            raise ValueError("TUM export must preserve nanosecond timestamps")
        stamps.append(int(seconds) * 1_000_000_000 + int(nanos))
        values.append([float(word) for word in words[1:]])
    data = np.array(values)
    if not np.array_equal(stamps, times) or data.shape != (len(times), 7):
        raise ValueError("TUM export does not cover the CSV trajectory")
    if not np.isfinite(data).all() or not np.allclose(
            data, np.column_stack((positions, quaternions)), rtol=1e-13, atol=1e-13):
        raise ValueError("TUM export and CSV poses differ")


def reference_segments(dataset, times):
    coverage = dataset / "state_groundtruth_estimate0/coverage.csv"
    if not coverage.exists():
        return np.zeros(len(times), dtype=int)
    with coverage.open() as stream:
        ranges = [(int(row["start_ns"]), int(row["end_ns"]))
                  for row in csv.DictReader(stream)]
    if (not ranges or any(start > end for start, end in ranges) or
            any(before[1] >= after[0] for before, after in zip(ranges, ranges[1:]))):
        raise ValueError("Invalid ground-truth coverage intervals")
    segments = np.full(len(times), -1, dtype=int)
    for i, (start, end) in enumerate(ranges):
        segments[(times >= start) & (times <= end)] = i
    return segments


def read_truth(dataset, times, *, body=False):
    with (dataset / "state_groundtruth_estimate0/data.csv").open() as stream:
        rows = [row for row in csv.reader(stream) if row and not row[0].startswith("#")]
    stamps = np.array([int(row[0]) for row in rows], dtype=np.int64)
    values = np.array([[float(value) for value in row[1:8]] for row in rows])
    selected = (times >= stamps[0]) & (times <= stamps[-1]) & (
        reference_segments(dataset, times) >= 0)
    query = (times[selected] - stamps[0]).astype(float) * 1e-9
    source = (stamps - stamps[0]).astype(float) * 1e-9
    positions = np.column_stack([np.interp(query, source, values[:, i]) for i in range(3)])
    rotations = matrix(Slerp(source, Rotation.from_quat(values[:, [4, 5, 6, 3]]))(query))
    if body:
        return selected, positions, rotations
    body_from_camera = read_calibration(dataset / "cam0/sensor.yaml")
    positions += np.einsum("nij,j->ni", rotations, body_from_camera[:3, 3])
    rotations = rotations @ body_from_camera[:3, :3]
    return selected, positions, rotations


def summarize(errors):
    if len(errors) == 0:
        raise ValueError("No error pairs: cannot report a passing metric")
    return {"rmse": float(np.sqrt(np.mean(errors ** 2))),
            "median": float(np.median(errors)), "p95": float(np.percentile(errors, 95)),
            "max": float(np.max(errors)), "samples": len(errors)}


def relative_errors(times, positions, rotations, truth_positions, truth_rotations,
                    interval_ns=1_000_000_000, tolerance_ns=1_000_000,
                    scale=1.0, segments=None):
    delta, _, angles = relative_error_vectors(
        times, positions, rotations, truth_positions, truth_rotations,
        interval_ns, tolerance_ns, scale, segments)
    return np.linalg.norm(delta, axis=1), angles


def relative_error_vectors(times, positions, rotations, truth_positions, truth_rotations,
                           interval_ns=1_000_000_000, tolerance_ns=1_000_000,
                           scale=1.0, segments=None):
    """Return translation error and truth displacement in each start frame, and angles."""
    ends = np.searchsorted(times, times + interval_ns)
    previous = np.maximum(ends - 1, 0)
    ends = np.minimum(ends, len(times) - 1)
    use_previous = abs(times[previous] - times - interval_ns) < abs(
        times[ends] - times - interval_ns)
    ends[use_previous] = previous[use_previous]
    starts = np.flatnonzero((ends > np.arange(len(times))) &
                           (abs(times[ends] - times - interval_ns) <= tolerance_ns))
    if segments is not None:
        starts = starts[segments[starts] == segments[ends[starts]]]
    ends = ends[starts]
    if len(starts) == 0:
        return np.empty((0, 3)), np.empty((0, 3)), np.array([])
    rt = np.swapaxes(truth_rotations[starts], 1, 2)
    re = np.swapaxes(rotations[starts], 1, 2)
    truth_delta = np.einsum("nij,nj->ni", rt, truth_positions[ends] - truth_positions[starts])
    estimate_delta = np.einsum("nij,nj->ni", re, positions[ends] - positions[starts])
    rotation = np.swapaxes(rt @ truth_rotations[ends], 1, 2) @ (re @ rotations[ends])
    angles = np.rad2deg(np.linalg.norm(rotation_from_matrix(rotation).as_rotvec(), axis=1))
    return scale * estimate_delta - truth_delta, truth_delta, angles


def trajectory_alignment(estimate, truth, mono):
    a = estimate - estimate.mean(axis=0)
    b = truth - truth.mean(axis=0)
    u, singular_values, vt = np.linalg.svd(a.T @ b)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)
    scale = 1.0
    if mono:
        variance = float(np.sum(a * a))
        if variance <= 1e-12:
            raise ValueError("Cannot align the scale of a stationary trajectory")
        scale = float(np.sum(singular_values * np.diag(correction))) / variance
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid monocular alignment scale")
    return scale * (a @ (u @ correction @ vt)) + truth.mean(axis=0), scale


def evaluate(dataset, trajectory, *, rpe_interval_ns=1_000_000_000, mono=False,
             max_frames=None, adjacent_interval_ns=50_000_000,
             timestamp_tolerance_ns=1_000_000):
    times, positions, rotations, valid, statuses = read_estimates(trajectory)
    manifest = Path(trajectory).parent / "run.json"
    metadata = json.loads(manifest.read_text()) if manifest.exists() else {}
    completed = metadata.get("completed", not manifest.exists())
    camera = read_camera_times(dataset)
    if metadata.get("image_rate_hz") and metadata.get("mode") == "stereo":
        with (dataset / "cam1/data.csv").open() as stream:
            right = {int(r[0]) for r in csv.reader(stream) if r and not r[0].startswith("#")}
        camera = camera[np.isin(camera, list(right))]
    expected = selected_camera_times(camera, manifest.parent, metadata, max_frames)
    bootstrap_unposed = 0
    required_times = expected
    if mono and metadata.get("mode") == "monocular" and len(times) >= 2:
        second = np.searchsorted(expected, times[1])
        if (times[0] == expected[0] and statuses[:2] == ["mono_initialized"] * 2
                and 0 < second < len(expected) and times[1] == expected[second]):
            bootstrap_unposed = int(second) - 1
            required_times = np.concatenate((expected[:1], expected[second:]))
    coverage = np.array_equal(times, required_times) and bool(valid.all())
    overlap, truth_positions, truth_rotations = read_truth(dataset, times)
    selected = overlap & valid
    # Do not remove invalid interior frames and then form misleading frame-index pairs.
    if not np.array_equal(selected, overlap):
        raise ValueError("Invalid trajectory poses in the truth-covered interval")
    aligned, scale = trajectory_alignment(positions[selected], truth_positions, mono)
    segments = reference_segments(dataset, times[selected])
    t, r = relative_errors(times[selected], positions[selected], rotations[selected],
                           truth_positions, truth_rotations, rpe_interval_ns,
                           tolerance_ns=timestamp_tolerance_ns,
                           scale=scale, segments=segments)
    t_frame, r_frame = relative_errors(times[selected], positions[selected], rotations[selected],
                                       truth_positions, truth_rotations, adjacent_interval_ns,
                                       tolerance_ns=timestamp_tolerance_ns,
                                       scale=scale, segments=segments)
    ate = np.linalg.norm(aligned - truth_positions, axis=1)
    result = {
        "passed": bool(completed) and coverage and
        (mono or (float(np.sqrt(np.mean(t ** 2))) < .02 and
                  float(np.sqrt(np.mean(r ** 2))) < 2)),
        "quality_threshold_applied": not mono, "bootstrap_unposed_frames": bootstrap_unposed,
        "complete": coverage, "run_completed": bool(completed),
        "expected_frames": len(expected), "output_frames": len(times),
        "valid_frames": int(valid.sum()), "truth_covered_frames": int(selected.sum()),
        "unscored_frames": int((~overlap).sum()),
        "max_output_gap_s": float(np.max(np.diff(times)) * 1e-9) if len(times) > 1 else None,
        "statuses": {status: statuses.count(status) for status in sorted(set(statuses))},
        "rpe_interval_s": rpe_interval_ns / 1_000_000_000,
        "scale_alignment": bool(mono), "scale": scale,
        "translation_rpe_m": summarize(t), "rotation_rpe_deg": summarize(r),
        "adjacent_translation_rpe_m": summarize(t_frame),
        "adjacent_rotation_rpe_deg": summarize(r_frame), ("ate_sim3_m" if mono else "ate_se3_m"): summarize(ate),
    }
    if mono and (dataset / "state_groundtruth_estimate0/coverage.csv").exists():
        local_scales = []
        scored_times = times[selected]
        estimate = positions[selected]
        for segment in np.unique(segments):
            mask = segments == segment
            if mask.sum() < 3:
                continue
            try:
                _, local_scale = trajectory_alignment(estimate[mask], truth_positions[mask], True)
            except ValueError:
                continue
            local_scales.append({"start_ns": int(scored_times[mask][0]),
                                 "end_ns": int(scored_times[mask][-1]),
                                 "frames": int(mask.sum()), "scale": local_scale})
        result["scale_by_reference_segment"] = local_scales
    return result


def export_truth(dataset, trajectory, path):
    times, _, _, _, _ = read_estimates(trajectory)
    selected, positions, rotations = read_truth(dataset, times)
    quaternions = rotation_from_matrix(rotations).as_quat()
    with path.open("w") as stream:
        for timestamp, position, quaternion in zip(times[selected], positions, quaternions):
            seconds, nanos = divmod(int(timestamp), 1_000_000_000)
            values = " ".join(f"{value:.16g}" for value in [*position, *quaternion])
            stream.write(f"{seconds}.{nanos:09d} {values}\n")


def plot_report(dataset, trajectory, path, *, mono=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times, positions, rotations, _, _ = read_estimates(trajectory)
    selected, truth, truth_rotations = read_truth(dataset, times)
    estimate = positions[selected]
    aligned, scale = trajectory_alignment(estimate, truth, mono)
    segments = reference_segments(dataset, times[selected])
    translation, rotation = relative_errors(times[selected], estimate, rotations[selected],
                                             truth, truth_rotations, scale=scale,
                                             segments=segments)
    alignment_name = "Sim3" if mono else "SE3"
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for i, segment in enumerate(np.unique(segments)):
        mask = segments == segment
        axes[0].plot(truth[mask, 0], truth[mask, 1], color="black", linewidth=1.4,
                     label="Ground truth" if i == 0 else None)
        axes[0].plot(aligned[mask, 0], aligned[mask, 1], color="C0", linewidth=1,
                     label=f"Estimate ({alignment_name} aligned)" if i == 0 else None)
    axes[0].set(xlabel="World x (m)", ylabel="World y (m)", title="Trajectory, XY view")
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[0].legend(fontsize=8)
    for axis, errors, limit, unit, title in zip(axes[1:], [translation * 100, rotation],
                                               [2, 2], ["cm", "degrees"], ["Translation", "Rotation"]):
        rmse = np.sqrt(np.mean(errors ** 2))
        axis.plot(errors, linewidth=.6)
        if not mono:
            axis.axhline(limit, color="tab:red", linestyle="--", label="RMSE acceptance threshold")
        axis.set(xlabel="Overlapping 1-second pair index", ylabel=f"RPE ({unit})",
                 title=f"{title} RPE: RMSE {rmse:.4f} {unit}")
        axis.grid(alpha=.25)
        axis.legend(fontsize=7)
    figure.suptitle(f"EuRoC trajectory · {alignment_name} alignment")
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="EuRoC mav0 directory")
    parser.add_argument("trajectory", type=Path, help="trajectory.csv from the keyframe executable")
    parser.add_argument("--mono", action="store_true",
                        help="Sim3 (scale) alignment for monocular trajectories")
    parser.add_argument("--rpe-interval-s", type=float, default=1.0,
                        help="RPE interval in seconds (default 1.0, EuRoC style)")
    parser.add_argument("--adjacent-interval-s", type=float, default=0.05,
                        help="Short-interval RPE in seconds (default 0.05; "
                             "use ~1/camera_rate for 30 Hz worldcode)")
    parser.add_argument("--timestamp-tolerance-s", type=float, default=0.001,
                        help="Pair matching tolerance in seconds (default 0.001; "
                             "worldcode 30 Hz jitter needs ~0.02)")
    parser.add_argument("--max-frames", type=int,
                        help="Check coverage of the requested input prefix")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--export-truth", type=Path, help="Export camera-frame truth at scored timestamps for independent tools")
    parser.add_argument("--plot", type=Path, help="Save trajectory and RPE plots")
    args = parser.parse_args()
    result = evaluate(args.dataset, args.trajectory, mono=args.mono,
                      max_frames=args.max_frames,
                      rpe_interval_ns=int(round(args.rpe_interval_s * 1e9)),
                      adjacent_interval_ns=int(round(args.adjacent_interval_s * 1e9)),
                      timestamp_tolerance_ns=int(round(args.timestamp_tolerance_s * 1e9)))
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n")
    if args.export_truth:
        export_truth(args.dataset, args.trajectory, args.export_truth)
    if args.plot:
        plot_report(args.dataset, args.trajectory, args.plot, mono=args.mono)
    print(report)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
