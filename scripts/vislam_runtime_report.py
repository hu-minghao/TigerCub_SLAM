#!/usr/bin/env python3
"""Summarize first-publication timing and asynchronous work without ground truth."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from evaluate_vislam import publication_summary, read_rows, replay_summary


def distribution(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {}
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Invalid duration")
    p50, p90, p95, p99 = np.percentile(a, [50, 90, 95, 99])
    return dict(mean=float(a.mean()), p50=p50, p90=p90, p95=p95, p99=p99,
                max=float(a.max()))


def worker(rows, *keys):
    stats = dict(Counter(row["status"] for row in rows))
    for key in keys:
        if rows and key in rows[0]:
            stats[key] = distribution([row[key] for row in rows if row[key]])
    return stats


def published_loop_correction(root, updates=()):
    """Compare raw and first-published IMU centres on matching exposures."""
    raw, online = root / "metric_loop_raw.csv", root / "online_poses.csv"
    if not raw.exists() or not online.exists():
        return {}

    def center(row):
        return np.array([float(row["odom_from_body_t" + axis]) for axis in "xyz"])

    before = {r["timestamp_ns"]: center(r) for r in read_rows(raw)}
    samples = [(int(r["frame"]), float(np.linalg.norm(center(r) - before[r["timestamp_ns"]])))
               for r in read_rows(online) if r["timestamp_ns"] in before]
    if not samples:
        return {}
    first = next(((frame, shift) for frame, shift in samples if shift > 1.e-6), (None, 0.))
    result = dict(matched=len(samples), first_changed_frame=first[0], first_shift_m=first[1],
                  last_frame=samples[-1][0], last_shift_m=samples[-1][1],
                  shift_m=distribution([shift for _, shift in samples]))
    update = next((r for r in updates if r.get("kind") == "loop"), None)
    if not update or update.get("timestamp_ns") not in before:
        return result
    frame = int(update["frame"])
    published = next((shift for i, shift in samples if i == frame), None)
    if published is None or not all(k in update for k in (
            "source", "reference", "shift_m", "tx", "ty", "tz", "qx", "qy", "qz", "qw")):
        return result
    # The logged loop shift is the matched constraint discrepancy. Evaluate
    # the optimized rigid transform at this exposure's IMU centre as well.
    p = before[update["timestamp_ns"]]
    t = np.array([float(update["t" + k]) for k in "xyz"])
    q = np.array([float(update["q" + k]) for k in "xyzw"])
    if not np.isfinite(q).all() or not np.linalg.norm(q) > 0 or not np.isfinite(t).all():
        raise ValueError("Invalid loop target")
    q /= np.linalg.norm(q)
    change = t + 2 * np.cross(q[:3], np.cross(q[:3], p) + q[3] * p)
    result["first_loop"] = dict(source=int(update["source"]), reference=int(update["reference"]),
                                frame=frame, constraint_shift_m=float(update["shift_m"]),
                                target_shift_m=float(np.linalg.norm(change)),
                                published_shift_m=published)
    return result


def history_stats(rows):
    stats = worker(rows, "ms", "joint_age_s")
    if not rows:
        return stats
    if "revisits" in rows[0]:
        # The installed count is cumulative within one tracking segment.
        # Several confirmations can reach the frontend in a single update.
        previous = 0
        updates = []
        for row in rows:
            count = int(row["revisits"])
            if count < previous:
                previous = 0
            if count > previous:
                updates.append(dict(frame=int(row["frame"]), count=count - previous,
                                    support=int(row["revisit_support"])))
            previous = count
        stats.update(revisits=sum(event["count"] for event in updates),
                     revisit_updates=updates)
    for key in ("gyro_locked", "gyro_applied"):
        if key in rows[0]:
            stats[key + "_frame"] = next(
                (int(row["frame"]) for row in rows if row[key] == "1"), None)
    for key, label in (("scale_source", "scale_proposals"),
                       ("tracking_mode", "tracking_mode")):
        if key in rows[0]:
            stats[label] = dict(Counter(row[key] for row in rows if row[key]))
    return stats


def check_edges(rows, vehicle=False):
    # The two independently verified directions form one loop. A delayed
    # historical estimate may replace odometry edges, never add a loop.
    accepted = Counter()
    previous_nodes = 0
    previous_segment = None
    for row in rows:
        segment = row["segment"]
        nodes = int(row["nodes"])
        # A vehicle can retain the visual graph over IMU discontinuities.
        # Node numbering restarts only when the map is discarded.
        graph = segment
        if vehicle:
            graph = "vehicle"
            if nodes == 1 and segment != previous_segment:
                accepted.clear()
            elif nodes != previous_nodes + 1:
                raise ValueError("Inconsistent loop nodes in segment " + segment)
            previous_nodes, previous_segment = nodes, segment
        if row["status"] == "accepted":
            accepted[graph] += 1
        expected = nodes - 1 + 2 * accepted[graph]
        if (int(row["edges"]) != expected or
                (row["status"] == "refit" and not accepted[graph])):
            raise ValueError("Inconsistent loop edges in segment " + segment)


def exposure_timing(timeline, states, packets, stamps, segments):
    """Interpolate the local replay clock at each offset-corrected exposure."""
    offsets = {int(r["timestamp_ns"]): int(r["offset_ns"]) for r in states}
    scheduled = np.array([int(r["scheduled_steady_ns"]) for r in packets], dtype=np.int64)
    if (np.diff(stamps) <= 0).any():
        raise ValueError("Unordered packet timestamps")
    samples = []
    for row in timeline:
        t = int(row["timestamp_ns"])
        if t not in offsets:
            continue
        t += offsets[t]
        i = np.searchsorted(stamps, t)
        if i >= len(stamps):
            continue
        if stamps[i] == t:
            due = int(scheduled[i])
        elif i == 0 or segments[i - 1] != segments[i] or stamps[i] - stamps[i - 1] > 20_000_000:
            continue
        else:
            gap = int(stamps[i] - stamps[i - 1])
            elapsed = int(t - stamps[i - 1])
            due = int(scheduled[i - 1]) + int(scheduled[i] - scheduled[i - 1]) * elapsed // gap
        samples.append((t, int(row["published_steady_ns"]), due))
    result = dict(frames=len(timeline), matched=len(samples))
    if not samples:
        return result
    sensor, published, due = np.array(samples, dtype=np.int64).T
    delta = (published - due) * 1.e-6
    # Keep early releases visible. A negative delta is not a processing time.
    result.update(scheduled_to_publish_ms=distribution(np.maximum(delta, 0.)),
                  early=int((delta < 0).sum()), over_50_ms=int((delta > 50.).sum()),
                  over_500_ms=int((delta > 500.).sum()),
                  elapsed_minus_sensor_ms=float((published[-1] - published[0]) -
                                                (sensor[-1] - sensor[0])) * 1.e-6)
    return result


def display_report(rows, timeline):
    """Measure distinct feature-pane paints, not polling ticks or compute FPS."""
    if not rows:
        return {}
    live = {int(row["frame"]): row for row in timeline}
    frames = [int(r["frame"]) for r in rows]
    rendered = np.array([int(r["painted_ns"]) for r in rows], dtype=np.int64)
    posted = np.array([int(r["posted_ns"]) for r in rows], dtype=np.int64)
    if (not live or any(i not in live for i in frames) or
            (np.diff(frames) <= 0).any() or (np.diff(rendered) <= 0).any() or
            (rendered < posted).any()):
        raise ValueError("Display log does not follow the frontend timeline")
    elapsed = np.diff(rendered) * 1e-6
    stats = dict(painted=len(frames), skipped=len(live) - len(frames),
                 coverage_pct=100 * len(frames) / len(live),
                 interval_ms=distribution(elapsed),
                 delivery_to_paint_ms=distribution((rendered - posted) * 1e-6))
    if len(elapsed):
        stats["painted_hz"] = 1000. / float(elapsed.mean())
    for name in ("queue_ms", "prepare_ms", "gui_ms", "paint_ms"):
        stats[name] = distribution([float(r[name]) for r in rows])
    samples = [float(r.get("sample_ms", 0)) for r in rows]
    stats["map_sample_ms"] = distribution([v for v in samples if v > 0])
    if "published_steady_ns" in timeline[0]:
        ages = []
        for r in rows:
            frame = live[int(r["frame"])]
            if int(r["timestamp_ns"]) != int(frame["timestamp_ns"]):
                raise ValueError("Display and camera timestamp mismatch")
            delay = (int(r["painted_ns"]) - int(frame["published_steady_ns"])) * 1e-6
            ages.append(delay + float(frame["published_ms"]) - float(frame["frame_start_ms"]))
        stats["frame_start_to_paint_ms"] = distribution(ages)
    return stats


def frame_timing(stage, paints):
    """Keep compute, GUI delivery and the gap between distinct paints separate."""
    frame = int(stage["frame"])
    sample = dict(frame=frame)
    for key, value in stage.items():
        if key.endswith("_ms") and value:
            sample[key] = float(value)
    # A skipped display sample must not inherit the next image's paint time.
    for i, row in enumerate(paints):
        if int(row["frame"]) != frame:
            continue
        painted = int(row["painted_ns"])
        sample["delivery_to_paint_ms"] = (painted - int(row["posted_ns"])) * 1.e-6
        if i:
            sample["paint_interval_ms"] = (painted - int(paints[i - 1]["painted_ns"])) * 1.e-6
        break
    return sample


def report(root):
    timeline = read_rows(root / "frontend_timeline.csv")
    stages = read_rows(root / "frontend_stages.csv")
    result = replay_summary(timeline, stages, int(timeline[0]["frame"]) if timeline else 0)
    snapshot = {}
    if (root / "frontend_waits.csv").is_file():
        # The mapping worker handles initial capture. The similarly named
        # stage in frontend_stages.csv only times direct backend reads.
        waits = read_rows(root / "frontend_waits.csv")
        if waits and "snapshot_ms" in waits[0]:
            snapshot["initial_wait_ms"] = distribution([r["snapshot_ms"] for r in waits])
    if (root / "tracking_snapshots.csv").is_file():
        rows = read_rows(root / "tracking_snapshots.csv")
        initial = [r for r in rows if r["retry"] == "0"]
        snapshot.update(requests=len(initial), retries=len(rows) - len(initial),
                        frames=distribution([len(r["frame_ids"].split()) for r in initial]))
        for name in ("keyframes", "points", "copied_observations", "retained_observations"):
            snapshot[name] = distribution([r[name] for r in initial])
        if initial and "multiview_points" in initial[0]:
            snapshot["multiview_points"] = distribution([r["multiview_points"] for r in initial])
            snapshot["protected_baseline_frames"] = sum(
                int(r["baseline_frame"]) >= 0 and r["baseline_frame"] in r["frame_ids"].split()
                for r in initial)
        if initial and "outside_recent" in initial[0]:
            selection = {k: sum(int(r[k]) for r in initial)
                         for k in ("fixed_frames", "baseline_frames", "covisible_frames",
                                   "spatial_frames", "temporal_frames", "outside_recent")}
            selection.update(
                ranked_snapshots=sum(int(r["candidate_frames"]) > 0 for r in initial),
                changed_sets=sum(int(r["outside_recent"]) > 0 for r in initial),
                oldest_outside_s=max(float(r["oldest_outside_s"]) for r in initial))
            for name in ("candidate_frames", "candidate_observations"):
                selection[name] = distribution([r[name] for r in initial])
            snapshot["selection"] = selection
    if snapshot:
        result["tracking_snapshot"] = snapshot
    if (root / "tracking_budget.csv").is_file():
        rows = read_rows(root / "tracking_budget.csv")
        if rows and "mature_inliers" in rows[0]:
            # Rechecking a flow or pre-PnP patch measurement is not a new
            # observation. Retain separate counts even if both checks pass.
            matching = {name: sum(int(r[name]) for r in rows)
                        for name in ("map_patch_attempts", "map_patch_matches", "map_patch_inliers",
                                     "mature_projected", "mature_visible", "mature_older_matches",
                                     "mature_candidates", "mature_attempts", "mature_matches",
                                     "mature_inliers", "anchor_attempts", "anchor_aligned",
                                     "anchor_inliers", "archive_candidates", "archive_attempts",
                                     "archive_matches", "archive_inliers") if name in rows[0]}
            matching.update(frames=len(rows),
                            mature_inlier_frames=sum(int(r["mature_inliers"]) > 0 for r in rows),
                            mature_inliers_flow_ge_60=sum(int(r["mature_inliers"]) for r in rows
                                                          if int(r["flow_tracked"]) >= 60))
            if (root / "vislam.csv").is_file():
                states = read_rows(root / "vislam.csv")
                if states and "anchor_current_pixels" in states[0]:
                    fused = [s for s in states if s["status"] == "fused"]
                    matching.update(fused_frames=len(fused))
                    for key in ("anchor_current_pixels", "mature_current_pixels"):
                        matching[key] = sum(int(s[key]) for s in fused)
            result["mono_map_matching"] = matching
    paints = []
    if (root / "display_timing.csv").is_file():
        paints = read_rows(root / "display_timing.csv")
        result["display"] = display_report(paints, timeline)
    durations = np.array([float(row["frontend_total_ms"]) for row in stages])
    result["slowest_frontend_frame"] = frame_timing(stages[int(durations.argmax())], paints)
    first = next((r for r in stages if float(r.get("relocalization_ms") or 0) > 0), None)
    if first is not None:
        result["first_relocalization"] = frame_timing(first, paints)
    intervals = np.diff([float(row["published_ms"]) for row in timeline])
    within = result["frames"] - result["over_50_ms"]
    result.update(name=root.name, frontend_ms=distribution(durations),
                  within_50_ms=within, within_50_pct=100. * within / result["frames"],
                  frontend_90pct_within_50_ms=10 * within >= 9 * result["frames"],
                  publish_interval_ms=distribution(intervals),
                  over_500_ms=int((durations > 500.).sum()),
                  intervals_over_500_ms=int((intervals > 500.).sum()))
    if len(timeline) > 1 and "timestamp_ns" in timeline[0]:
        # replay_summary verifies consecutive frames. The last exposure
        # has no next timestamp with which to compare its processing time.
        periods = np.diff([int(r["timestamp_ns"]) for r in timeline]) * 1e-6
        if (periods <= 0.).any():
            raise ValueError("Invalid camera period")
        on_time = int((durations[:-1] <= periods).sum())
        result.update(camera_period_ms=distribution(periods),
                      measured_periods=len(periods), within_camera_period=on_time,
                      within_camera_period_pct=100. * on_time / len(periods))
    run = {}
    if (root / "run.json").exists():
        run = json.loads((root / "run.json").read_text())
        keys = ("completed", "mode", "online_vislam", "gnss_mode", "loop_model", "compare_loop_models",
                "async_history", "metric_loop_dropped", "realtime_priority", "vehicle_motion",
                "vi_final_policy", "vi_final_executed", "vi_final_ground_height_m", "vi_revisits")
        result.update({k: run[k] for k in keys if k in run})
        # Bootstrap can precede frontend_stages.csv. Count only measured
        # successes, with the full completed run as a second denominator.
        if run.get("completed") and "frames" in run:
            count = int(run["frames"])
            if count < result["frames"]:
                raise ValueError("More frontend samples than input frames")
            result.update(input_frames=count, unprofiled_frames=count - result["frames"],
                          within_50_pct_lower_bound=100. * within / count,
                          all_input_90pct_guaranteed=10 * within >= 9 * count)
    if (root / "runtime_evaluation.json").exists():
        gui = json.loads((root / "runtime_evaluation.json").read_text())
        result["runtime_evaluation"] = gui.get("online_body", gui)
        if "global_body" in gui:
            result["runtime_global_evaluation"] = gui["global_body"]
        if "vi_global_body" in gui:
            result["runtime_vi_global_evaluation"] = gui["vi_global_body"]
        if gui.get("rtk_position_reference"):
            result.update(rtk_position_reference=True, runtime_map_ate_cm=gui.get("ate_cm"),
                          live_vi_map=gui.get("live_vi_map"))
    if (root / "gnss_summary.json").exists():
        summary = json.loads((root / "gnss_summary.json").read_text())
        # Keep GNSS counters in timing reports without exporting the receiver location.
        fields = ("mode", "aligned", "epochs", "updates", "rejected", "poses", "coasting")
        result["gnss"] = {k: summary[k] for k in fields if k in summary}
    if (root / "imu_odometry.csv").exists():
        odometry = read_rows(root / "imu_odometry.csv")
        stamps, updates, segments = (np.array([int(row[k]) for row in odometry],
                                               dtype=np.int64)
                                     for k in ("timestamp_ns", "last_update_ns", "segment"))
        imu = publication_summary(odometry, stamps, updates, segments)
        if imu:
            result["imu"] = imu
        if (odometry and "scheduled_steady_ns" in odometry[0] and
                "published_steady_ns" in timeline[0] and (root / "vislam.csv").exists()):
            result["exposure_timing"] = exposure_timing(
                timeline, read_rows(root / "vislam.csv"), odometry, stamps, segments)
    if (root / "metric_history.csv").exists():
        history = read_rows(root / "metric_history.csv")
        result["history"] = history_stats(history)
    if (root / "metric_revisits.csv").exists():
        searches = read_rows(root / "metric_revisits.csv")
        stats = worker(searches, "queue_ms", "search_ms")
        stats["dropped"] = max((int(row["dropped"]) for row in searches), default=0)
        result["wide_revisit"] = stats
    if (root / "metric_solver.csv").exists():
        solver = read_rows(root / "metric_solver.csv")
        result["solver"] = worker(solver, "queue_ms", "solve_ms", "revisit_ms", "align_ms",
                                  "fit_ms", "archive_ms", "ceres_ms", "linear_ms")
    if (root / "metric_loops.csv").exists():
        loops = read_rows(root / "metric_loops.csv")
        check_edges(loops, run.get("vehicle_motion", False))
        result["loops"] = worker(loops, "queue_ms", "work_ms")
        result["loops"]["graph_ms"] = distribution(
            [row["graph_ms"] for row in loops if float(row["graph_ms"]) > 0])
        updates = []
        if (root / "metric_loop_updates.csv").exists():
            updates = read_rows(root / "metric_loop_updates.csv")
            result["loops"]["latency_ms"] = distribution([row["latency_ms"] for row in updates])
            result["loops"]["applied"] = len(updates)
            if updates and "kind" in updates[0]:
                result["loops"]["applied_by_kind"] = dict(Counter(row["kind"] for row in updates))
                result["loops"]["loop_latency_ms"] = distribution(
                    [row["latency_ms"] for row in updates if row["kind"] == "loop"])
        # Legacy stereo expresses the graph target in a different gauge.
        same_frame = run.get("mode") == "monocular" or run.get("multiview_odometry")
        correction = published_loop_correction(root, updates if same_frame else ())
        if correction:
            result["loops"]["online_correction"] = correction
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([report(run) for run in args.runs], indent=2, allow_nan=False))
