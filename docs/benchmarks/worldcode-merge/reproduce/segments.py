#!/usr/bin/env python3
"""Separate 2 s odometry drift in and outside the synthetic occlusion intervals."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
import compare_mono_vio as vio
import evaluate_euroc as euroc


def common_exposures(mav0, runs, interval=None):
    """Intersect body outputs and cut at every method's explicit or implicit gap."""
    camera = euroc.read_camera_times(mav0)
    valid, xyz, rotations = euroc.read_truth(mav0, camera, body=True)
    truth_times = camera[valid]
    times = truth_times
    if interval is not None:
        seconds = (truth_times - camera[0]) * 1.e-9
        times = truth_times[(seconds >= interval[0]) & (seconds < interval[1])]
    reference = euroc.reference_segments(mav0, truth_times)
    streams, breaks = [], set()
    for root in runs:
        if interval is None:
            info = json.loads((root / "run.json").read_text())
            if (not info["completed"] or not info["metric_scale"] or not info["gravity_aligned"]
                    or info["frames"] != len(camera)):
                raise ValueError(f"Expected a complete, metric VI replay at {root}")
        stamps, poses = vio.canonical(
            *vio.body_csv(root / "online_poses.csv", "odom_from_body_"), camera)
        cuts, _ = vio.run_continuity(root)
        breaks.update(cuts)
        gaps = np.diff(stamps)
        breaks.update(map(int, stamps[1:][gaps > 1.5 * np.median(gaps)]))
        streams.append((stamps, poses))
        times = np.intersect1d(times, stamps, assume_unique=True)
    if len(times) < 3:
        raise ValueError("No common exposure interval")
    columns = np.searchsorted(truth_times, times)
    truth, rotation = xyz[columns], rotations[columns]
    segments = vio.comparison_segments(times, reference[columns], breaks)
    aligned_streams = [raw[np.searchsorted(stamps, times)] for stamps, raw in streams]
    return camera, times, truth, rotation, segments, aligned_streams


def compare(mav0, runs, intervals):
    """Return per-run scores using identical, complete pairs for each condition."""
    camera, times, truth, rotation, segments, streams = common_exposures(mav0, runs)
    seconds = (times - camera[0]) * 1.e-9
    inside = np.zeros(len(times), dtype=bool)
    for begin, end in intervals:
        inside |= (begin <= seconds) & (seconds < end)
    segments += np.r_[0, np.cumsum(inside[1:] != inside[:-1])]
    for i, poses in enumerate(streams):
        aligned, _ = euroc.trajectory_alignment(poses[:, :3], truth, False)
        position_error = np.linalg.norm(aligned - truth, axis=1) * 100
        for name, select in (("during", inside), ("outside", ~inside)):
            if select.sum() < 3:
                raise ValueError(f"Insufficient samples {name} the treatment intervals")
            result = vio.score(times[select], poses[select], truth[select], rotation[select],
                               segments[select])
            row = dict(window=name, samples=int(select.sum()),
                       aligned_rmse_cm=np.sqrt(np.mean(position_error[select] ** 2)))
            for key in ("pairs_2s", "rpe_2s_cm", "rpe_2s_p95_cm", "rpe_2s_deg"):
                row[key] = result.get(key)
            yield i, row


def initial_interval(mav0, runs, intervals):
    """Diagnose failures on the common prefix. Never label this as full-run accuracy."""
    camera, times, truth, rotation, parts, streams = common_exposures(mav0, runs, intervals[0])
    frame_ids = set(np.searchsorted(camera, times).tolist())
    for i, poses in enumerate(streams):
        result = vio.score(times, poses, truth, rotation, parts)
        row = dict(first=min(frame_ids), last=max(frame_ids), samples=len(times))
        for key in ("pairs_2s", "rpe_2s_cm", "rpe_2s_p95_cm", "rpe_2s_deg"):
            row[key] = result.get(key)
        with (runs[i] / "tracking_budget.csv").open() as f:
            tracking = [r for r in csv.DictReader(f) if int(r["frame"]) in frame_ids]
        row["tracked_frames"] = len(tracking)
        for name in ("track_ray_checked", "track_ray_rejected", "track_prefilter_checked",
                     "track_prefilter_rejected", "near_dominated", "background_refit",
                     "temporal_verified"):
            row[name] = (sum(int(r[name]) for r in tracking)
                         if tracking and name in tracking[0] else None)
        yield i, row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mav0", type=Path)
    parser.add_argument("runs", type=Path, nargs="+", help="completed runs unless using --first-interval")
    parser.add_argument("--settings", type=Path, help="room1_stress.py output settings.json")
    parser.add_argument("--first-interval", action="store_true",
                        help="include interrupted runs for first-interval RPE diagnostics only")
    args = parser.parse_args()
    settings = args.settings or args.mav0.resolve().parents[1] / "settings.json"
    intervals = json.loads(settings.read_text())["moving_intervals_s"]
    writer = None
    diagnostic = initial_interval if args.first_interval else compare
    for i, result in diagnostic(args.mav0, args.runs, intervals):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=["run", *result], lineterminator="\n")
            writer.writeheader()
        writer.writerow(dict(run=str(args.runs[i]), **result))
