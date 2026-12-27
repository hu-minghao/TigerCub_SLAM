"""Audit a complete, fixed-clock KITTI 00 monocular VISLAM run without ground truth."""

import argparse
import bisect
import collections
import csv
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stamps(path):
    with path.open() as stream:
        times = [int(line.split(",")[0]) for line in stream if line.strip() and not line.startswith("#")]
    require(times and all(x < y for x, y in zip(times, times[1:])), f"Invalid clock in {path}")
    return times


def rows(path):
    with path.open() as stream:
        yield from csv.DictReader(stream)


def audit(dataset, run):
    meta = json.loads((run / "run.json").read_text())
    require(meta["mode"] == "monocular" and meta["vehicle_motion"] and
            meta["multiview_odometry"] and meta["gnss_mode"] == "off" and
            not meta["estimate_time_offset"] and not meta["online_calibration"] and
            meta["inertial_ba"] and meta["inertial_solver"] == "multiview" and
            meta["gravity_aligned"] and meta["completed"],
            "Expected a complete, fixed-calibration vehicle mono VI run without GNSS")
    offset = round(meta["camera_imu_offset_s"] * 1e9)
    camera = stamps(dataset / "cam0/data.csv")
    imu = stamps(dataset / "imu0/data.csv")
    require(len(camera) == meta["frames"], "Partial sequence")
    live = list(rows(run / "online_odometry_state.csv"))
    require(live and [int(r["timestamp_ns"]) for r in live] == camera[int(live[0]["frame"]):],
            "Missing online camera output after initialization")
    exposures = {int(r["timestamp_ns"]) + offset for r in live}
    packets = set(imu)
    # Count gaps in the raw IMU stream, including the interpolation brackets.
    gaps = [0]
    for x, y in zip(imu, imu[1:]):
        gaps.append(gaps[-1] + (y - x > 20_000_000))

    def covered(start, end):
        i = bisect.bisect_right(imu, start) - 1
        j = bisect.bisect_left(imu, end)
        return 0 <= i <= j < len(imu) and gaps[i] == gaps[j]

    valid = [False] + [covered(a + offset, b + offset) for a, b in zip(camera, camera[1:])]
    trajectory = list(rows(run / "trajectory_imu.csv"))
    require([int(r["timestamp_ns"]) for r in trajectory if r["valid"] == "1"] == camera,
            "Incomplete final trajectory")
    require(all(math.isfinite(float(r[k])) for r in trajectory
                for k in ("tx", "ty", "tz", "qx", "qy", "qz", "qw")), "Non-finite final pose")
    coverage = list(rows(run / "multiview_coverage.csv"))
    require(len(coverage) == len(camera), "Incomplete coverage log")
    selected = set()
    previous = None
    factors = unsupported = 0
    for i, r in enumerate(coverage):
        require(int(r["frame"]) == i and int(r["timestamp_ns"]) == camera[i],
                f"Exposure mismatch at frame {i}")
        has_motion = valid[i] or (i + 1 < len(valid) and valid[i + 1])
        require(int(r["imu_from_previous"]) == valid[i] and
                int(r["motion_supported"]) == has_motion, f"Wrong motion coverage at {i}")
        unsupported += not has_motion
        active = False
        if int(r["selected"]):
            selected.add(i)
            if previous is not None:
                active = covered(camera[previous] + offset, camera[i] + offset)
            previous = i
        require(int(r["imu_from_previous_selected"]) == active, f"Wrong selected IMU edge at {i}")
        factors += active
        if i and not valid[i]:
            require({i - 1, i} <= selected, f"Lost visual endpoint at IMU cut {i}")

    loops = list(rows(run / "multiview_loops.csv"))
    if meta["loop_model"] != "off":
        require(meta["metric_loop_accepted"] > 0 and loops, "Expected a KITTI 00 loop")
        pairs = {(int(r["reference"]), int(r["current"])) for r in loops}
        require(len(pairs) == len(loops) == 2 * meta["metric_loop_accepted"],
                "Missing or duplicate terminal loop pair")
        for r in rows(run / "metric_loop_updates.csv"):
            i = int(r["frame"])
            require(int(r["reference"]) < int(r["source"]) < i and
                    int(r["timestamp_ns"]) == camera[i], f"Non-causal loop correction at {i}")
    else:
        require(not loops, "Terminal loop despite disabled loop detection")
    cross_gap = 0
    for loop in loops:
        a, b = int(loop["reference"]), int(loop["current"])
        require(a < b and {a, b} <= selected, "A verified loop lost an endpoint in final BA")
        cross_gap += not covered(camera[a] + offset, camera[b] + offset)
    last = None
    published = 0
    for sample in rows(run / "imu_odometry.csv"):
        t, anchor = int(sample["timestamp_ns"]), int(sample["last_update_ns"])
        require(t in packets and (last is None or t > last), f"Invalid output timestamp {t}")
        require(anchor in exposures and anchor <= t and covered(anchor, t),
                f"Invalid propagation at {t}")
        require(all(math.isfinite(float(sample[k])) for k in
                    ("px", "py", "pz", "vx", "vy", "vz", "qx", "qy", "qz", "qw")),
                f"Non-finite odometry at {t}")
        last = t
        published += 1
    require(published > 0, "No packet odometry")
    require([int(r["timestamp_ns"]) for r in rows(run / "online_poses.csv")] ==
            [int(r["timestamp_ns"]) for r in live], "Camera odometry time mismatch")
    vi = list(rows(run / "vislam.csv"))
    index = {t: i for i, t in enumerate(camera)}
    require(vi and [int(r["timestamp_ns"]) for r in vi] ==
            camera[index[int(vi[0]["timestamp_ns"])]:], "Missing or duplicate VI update")
    for r in vi:
        i = index[int(r["timestamp_ns"])]
        require(valid[i] == (r["status"] != "imu_gap"),
                f"Mismatch between active VI and IMU coverage at {i}")
        require(int(r["offset_ns"]) == offset, f"Clock changed at {i}")
    require(sum(r["status"] == "initialized" for r in vi) == 1 and
            any(r["status"] == "fused" for r in vi), "No continuous VI alignment")
    require(all(float(r["metric_scale"]) == 1. for r in vi if r["status"] == "fused"),
            "A fused short window was not in metres")
    first = int(live[0]["frame"])
    scaled_frames = []
    gap_log = run / "visual_gap.csv"
    if gap_log.exists():
        logged = list(rows(gap_log))
        require([int(r["timestamp_ns"]) for r in logged] ==
                [t for i, t in enumerate(camera) if i >= first and not valid[i]],
                "Visual gap log differs from measured IMU coverage")
        start = frozen = None
        for row in logged:
            i = index[int(row["timestamp_ns"])]
            scale = float(row["increment_scale"])
            if scale == 1.:
                start = frozen = None
                continue
            require(row["tracked"] == "1" and .7 < scale < 1.3,
                    f"Invalid fallback scale at frame {i}")
            if valid[i - 1]:
                start = i - 1
                frozen = scale
            else:
                require(start is not None and i == scaled_frames[-1] + 1 and scale == frozen,
                        f"Changed scale inside a visual-only interval at frame {i}")
            require(camera[i] - camera[start] <= 2_000_000_000 and
                    camera[i] - camera[i - 1] <= 250_000_000,
                    f"Expired gap scale at frame {i}")
            scaled_frames.append(i)
    resumed = {index[int(b["timestamp_ns"])]: int(b["fixed_pixels"])
               for a, b in zip(vi, vi[1:])
               if a["status"] == "imu_gap" and b["status"] == "fused"}
    keyframes = {int(r["frame"]) for r in rows(run / "keyframe_events.csv")
                 if r["stage"] == "processed" and int(r["frame"]) > first}
    fallback = {i for i in keyframes if not valid[i]}
    bundles = {int(r["frame"]) for r in rows(run / "local_ba_feedback.csv")
               if r["event"] == "inline" and r["applied"] == "1" and int(r["frame"]) > first}
    require(bundles == fallback, f"Visual BA outside missing-IMU keyframes or omitted at "
                                 f"{sorted(bundles ^ fallback)}")
    return dict(frames=len(camera), first_online=first, online=len(live),
                visual_gap_bundles=len(bundles),
                gap_scaled_frames=len(scaled_frames),
                fixed_pixels_at_restart=resumed,
                packet_outputs=published, uncovered_intervals=valid[1:].count(False),
                gap_groups=sum(not valid[i] and (i == 1 or valid[i-1]) for i in range(1, len(valid))),
                visual_only=unsupported, selected=len(selected), imu_edges=factors,
                imu_refits=sum(float(r["imu_scale_applied"]) != 1. for r in vi),
                road_refits=sum(float(r["road_scale_applied"]) != 1. for r in vi),
                closure_edges=len(loops), cross_gap_closures=cross_gap,
                statuses=collections.Counter(r["status"] for r in vi))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="KITTI 00 mav0 directory")
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.dataset, args.run), indent=2))
