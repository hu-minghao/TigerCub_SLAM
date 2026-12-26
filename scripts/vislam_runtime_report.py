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


def check_edges(rows):
    # The two independently verified directions form one loop. A delayed
    # historical estimate may replace odometry edges, never add a loop.
    accepted = Counter()
    for row in rows:
        segment = row["segment"]
        if row["status"] == "accepted":
            accepted[segment] += 1
        expected = int(row["nodes"]) - 1 + 2 * accepted[segment]
        if (int(row["edges"]) != expected or
                (row["status"] == "refit" and not accepted[segment])):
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


def report(root):
    timeline = read_rows(root / "frontend_timeline.csv")
    stages = read_rows(root / "frontend_stages.csv")
    result = replay_summary(timeline, stages, int(timeline[0]["frame"]) if timeline else 0)
    if (root / "display_timing.csv").is_file():
        result["display"] = display_report(read_rows(root / "display_timing.csv"), timeline)
    durations = np.array([float(row["frontend_total_ms"]) for row in stages])
    intervals = np.diff([float(row["published_ms"]) for row in timeline])
    within = result["frames"] - result["over_50_ms"]
    result.update(name=root.name, frontend_ms=distribution(durations),
                  within_50_ms=within, within_50_pct=100. * within / result["frames"],
                  frontend_90pct_within_50_ms=10 * within >= 9 * result["frames"],
                  publish_interval_ms=distribution(intervals),
                  over_500_ms=int((durations > 500.).sum()),
                  intervals_over_500_ms=int((intervals > 500.).sum()))
    if (root / "run.json").exists():
        run = json.loads((root / "run.json").read_text())
        keys = ("completed", "mode", "online_vislam", "gnss_mode", "loop_model", "compare_loop_models",
                "async_history", "metric_loop_dropped", "realtime_priority")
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
        check_edges(loops)
        result["loops"] = worker(loops, "queue_ms", "work_ms")
        result["loops"]["graph_ms"] = distribution(
            [row["graph_ms"] for row in loops if float(row["graph_ms"]) > 0])
        if (root / "metric_loop_updates.csv").exists():
            updates = read_rows(root / "metric_loop_updates.csv")
            result["loops"]["latency_ms"] = distribution([row["latency_ms"] for row in updates])
            result["loops"]["applied"] = len(updates)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([report(run) for run in args.runs], indent=2, allow_nan=False))
