#!/usr/bin/env python3
"""Score first-published and batch VI body poses on WorldCode camera timestamps."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import compare_mono_vio as vio
import evaluate_euroc as euroc
import vislam_runtime_report as runtime


def evaluate(dataset, run, online_frame="odom", *, online_only=False):
    if online_frame not in ("odom", "map"):
        raise ValueError("Expected odom or map")
    manifest = json.loads((run / "run.json").read_text())
    if not all(manifest.get(k) for k in ("completed", "online_vislam", "metric_scale",
                                         "gravity_aligned")):
        raise ValueError("Expected a completed metric VI run")
    if not online_only and not manifest.get("inertial_ba"):
        raise ValueError("Expected a completed metric VI run with terminal optimization")
    camera = euroc.read_camera_times(dataset)
    if manifest["mode"] == "stereo":
        with (dataset / "cam1/data.csv").open() as stream:
            right = [int(r[0]) for r in csv.reader(stream) if r and not r[0].startswith("#")]
        camera = camera[np.isin(camera, right)]
    times = euroc.selected_camera_times(camera, run, manifest)
    if len(times) != manifest["frames"] or len(times) < 3:
        raise ValueError("Expected the entire rate-limited input")
    cuts, continuity = vio.run_continuity(run)
    states = runtime.read_rows(run / "vislam.csv")
    first = next((int(row["timestamp_ns"]) for row in states
                  if row["status"] == "initialized"), None)
    if first is None or first not in times:
        raise ValueError("Missing VI initialization on the selected camera clock")
    report = dict(online_frame=online_frame, source_frames=len(camera), selected_frames=len(times),
                  input_hz=(len(times)-1)*1e9 / (times[-1]-times[0]),
                  segments=continuity["segment_count"],
                  imu_bridge=continuity["status_counts"].get("imu_bridge", 0))
    expected = times
    if not online_only and manifest["mode"] == "monocular":
        init = json.loads((run / "monocular_initialization.json").read_text())
        anchor = init.get("anchor_frame", 0)
        start = init["second_frame"] - init.get("verified_history", 0)
        expected = euroc.monocular_terminal_times(run, times, anchor, start,
                                                  init["second_frame"])
        report["backfilled"] = len(expected) - (1 + len(times) - start)
    for label, filename, prefix, limit in (
            ("online", "online_poses.csv", online_frame + "_from_body_", 2.0),
            ("final", "trajectory_imu.csv", "", 1.5)):
        if online_only and label == "final":
            continue
        stamps, poses = vio.body_csv(run / filename, prefix)
        stamps, poses = vio.canonical(stamps, poses, times)
        if label == "online":
            expected_stream = times[times >= first]
        else:
            expected_stream = expected
        mask, xyz, rotation = euroc.read_truth(dataset, stamps, body=True)
        covered = stamps[mask]
        if len(covered) < 3:
            raise ValueError("Insufficient truth coverage")
        segments = vio.comparison_segments(
            covered, euroc.reference_segments(dataset, covered),
            cuts if label == "online" else ())
        score = vio.score(covered, poses[mask], xyz, rotation, segments,
                          tolerance_ns=20_000_000)
        complete = np.array_equal(stamps, expected_stream) and bool(mask.all())
        passed = (complete and score["ate_cm"] < limit and
                  score.get("rpe_2s_cm", np.inf) < limit and
                  (label == "final" or report["segments"] == 1))
        report[label] = dict(output=len(stamps), scored=len(covered),
                             first_s=(stamps[0]-times[0])*1e-9,
                             complete=complete, passed=bool(passed),
                             ate_cm=score["ate_cm"], pairs=score["pairs_2s"],
                             rpe_2s_cm=score.get("rpe_2s_cm"))
    stats = runtime.report(run)
    costs = stats["frontend_ms"]
    report["frontend"] = dict(timed=stats["frames"], p50_ms=costs["p50"],
                              throughput_hz=stats["pairs_per_second"],
                              p95_ms=costs["p95"], max_ms=costs["max"],
                              within_50_ms_pct=stats["within_50_pct"],
                              over_500_ms=stats["over_500_ms"],
                              exposure_timing=stats.get("exposure_timing"))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Prepared WorldCode mav0")
    parser.add_argument("run", type=Path)
    parser.add_argument("--online-frame", choices=("odom", "map"), default="odom",
                        help="Use first-published body poses in the odometry or map frame")
    parser.add_argument("--online-only", action="store_true",
                        help="Score just the first-published poses for a frontend trial")
    args = parser.parse_args()
    result = evaluate(args.dataset, args.run, args.online_frame, online_only=args.online_only)
    print(json.dumps(result, indent=2, allow_nan=False))
    passed = result["online"]["passed"] and (args.online_only or result["final"]["passed"])
    raise SystemExit(0 if passed else 1)
