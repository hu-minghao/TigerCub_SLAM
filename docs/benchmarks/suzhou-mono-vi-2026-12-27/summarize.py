#!/usr/bin/env python3
"""Recompute the 2026-12-27 Suzhou tables from six completed runs, read-only."""

import argparse
import csv
import json
from pathlib import Path
import sys

from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from evaluate_rtk_vislam import compare
from vislam_runtime_report import report


def rows(path, name):
    with (path / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def require(condition, path, message):
    if not condition:
        raise ValueError(f"{path}: {message}")


def snapshots(path, meta, timing):
    # These recordings have no retired keyframes. Use the actual fixed prefix
    # in each revision, not the keyframe sequence from a different execution.
    init = json.loads((path / "monocular_initialization.json").read_text())
    accepted = {int(r["frame"]) for r in rows(path, "keyframe_events")
                if r["stage"] == "accepted"}
    keys = sorted(accepted | {int(init["anchor_frame"]), int(init["second_frame"])},
                  reverse=True)
    require(len(keys) == meta["keyframes"] and not meta["keyframe_lifecycle"]["retired"],
            path, "cannot reconstruct this keyframe history")
    capacity = meta["tracking_budget"]["max_frames"]
    total = changed = order_only = protected = retained = 0
    for r in rows(path, "tracking_snapshots"):
        if int(r["retry"]):
            continue
        total += 1
        ref = int(r["reference"])
        ids = list(map(int, r["frame_ids"].split()))
        fixed = ids[:int(r["fixed_frames"])]
        prefix = set(fixed)
        temporal = (fixed + [k for k in keys if k <= ref and k not in prefix])[:capacity]
        extra = set(ids) - set(temporal)
        valid = (len(set(ids)) == len(ids) == len(temporal)
                 and ids[:2] == [ref - 1, ref] and max(ids) <= ref
                 and len(extra) == int(r["outside_recent"])
                 and (meta["spatial_keyframes"] or ids == temporal))
        require(valid, path, f"snapshot mismatch at frame {r['frame']}")
        changed += bool(extra)
        order_only += not extra and ids != temporal
        pair = {int(r["baseline_frame"]), int(r["baseline_partner"])}
        if min(pair) >= 0:
            protected += 1
            retained += pair <= prefix
    selection = timing["tracking_snapshot"]["selection"]
    require(total == timing["frames"] and changed == selection["changed_sets"],
            path, "snapshot and timing counts disagree")
    return dict(requests=total, protected_pairs=protected, retained_pairs=retained,
                order_only=order_only, **{k: selection[k] for k in (
                    "ranked_snapshots", "changed_sets", "outside_recent", "oldest_outside_s",
                    "baseline_frames", "covisible_frames", "spatial_frames")})


def max_interval_ms(records, field):
    stamps = [int(r[field]) for r in records]
    return max(b - a for a, b in zip(stamps, stamps[1:])) / 1_000_000


def calibration(path):
    states = rows(path, "vislam")
    last = states[-1]
    # body_T_cam0 in yuanxiang_mono_imu_config.yaml, camera to IMU.
    nominal = Rotation.from_matrix([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    estimate = Rotation.from_quat([float(last["qbc_" + c]) for c in "xyzw"])
    delta = (estimate * nominal.inv()).as_rotvec()
    return dict(rotation_delta_rad=delta.tolist(),
                translation_m=[float(last["tbc_" + c]) for c in "xyz"],
                gyro_bias_rad_s=[float(last["bg" + c]) for c in "xyz"],
                accel_bias_m_s2=[float(last["ba" + c]) for c in "xyz"],
                zupt_frames=sum(s["zupt"] == "1" for s in states),
                translation_active_frames=sum(s["translation_active"] == "1" for s in states))


def describe(path, score, group, frames):
    meta = json.loads((path / "run.json").read_text())
    online = group == "gui_online"
    expected = dict(completed=True, frames=frames, mode="monocular", vehicle_ground=True,
                    gnss_mode="off", online_vislam=True, async_history=True,
                    mono_map_matching=True, spatial_keyframes=group != "temporal",
                    loop_model="off" if online else "4dof", vi_revisits=not online,
                    vi_final_policy="off" if online else "auto", vi_final_executed=not online)
    for key, value in expected.items():
        require(meta.get(key) == value, path, f"expected {key}={value}")
    timing = report(path)
    require(bool(timing.get("display")) == online, path, "unexpected display timing")
    imu = rows(path, "imu_odometry")
    poses = rows(path, "online_poses")
    first = int(poses[0]["frame"])
    require([int(r["frame"]) for r in poses] == list(range(first, frames)),
            path, "non-contiguous camera trajectory")
    require(all(int(b["timestamp_ns"]) > int(a["timestamp_ns"])
                for a, b in zip(imu, imu[1:])), path, "IMU timestamps out of order")
    stages = rows(path, "frontend_stages")
    worst = max(stages, key=lambda r: float(r["frontend_total_ms"]))
    frontend = dict(timed=timing["frames"], within_50=timing["within_50_ms"],
                    within_50_pct=timing["within_50_pct"],
                    all_input_lower_pct=timing["within_50_pct_lower_bound"],
                    over_500=timing["over_500_ms"], ms=timing["frontend_ms"],
                    slowest_frame=int(worst["frame"]),
                    relocalization_on_slowest_ms=float(worst["relocalization_ms"]))
    if online:
        display = timing["display"]
        painted = next((r for r in rows(path, "display_timing") if r["frame"] == worst["frame"]), None)
        frontend["gui"] = dict(painted=display["painted"], skipped=display["skipped"],
                               p90_start_to_paint_ms=display["frame_start_to_paint_ms"]["p90"],
                               p90_delivery_to_paint_ms=display["delivery_to_paint_ms"]["p90"],
                               delivery_on_slowest_ms=float(painted["age_ms"]) if painted else None,
                               interval_on_slowest_ms=float(painted["interval_ms"]) if painted else None)
    # In online-only runs the export at shutdown is the last local map.
    # Keep it separate from a solved terminal trajectory.
    accuracy = {k: score[k] for k in ("global", "odom", "imu", "local", "live_map",
                                     "pre_loop", "pre_batch", "terminal") if k in score}
    if online:
        accuracy["end_map"] = accuracy.pop("terminal")
    return dict(run=path.name, settings=expected, verified_loops=score["metric_loop_verified"],
                accepted_loops=score["metric_loop_accepted"], td_ms=score["td_range_ms"],
                first_frame=first, online_poses=len(poses), imu_packets=len(imu),
                imu_segments=len({r["segment"] for r in imu}),
                max_sensor_gap_ms=max_interval_ms(imu, "timestamp_ns"),
                max_publish_gap_ms=max_interval_ms(imu, "published_steady_ns"),
                accuracy=accuracy, calibration=calibration(path),
                frontend=frontend, snapshots=snapshots(path, meta, timing),
                matching=timing["mono_map_matching"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verified", type=Path, help="parent of temporal-B1, spatial-B1, etc.")
    parser.add_argument("--gui", type=Path, required=True, nargs=2, metavar=("GUI_B1", "GUI_B2"))
    parser.add_argument("--rtk", type=Path, required=True, nargs=2, metavar=("RTK_B1", "RTK_B2"))
    args = parser.parse_args()
    summary = {}
    for i, frames in enumerate((2452, 2087)):
        bag = f"B{i + 1}"
        groups = dict(temporal=args.verified / ("temporal-" + bag),
                      spatial=args.verified / ("spatial-" + bag), gui_online=args.gui[i])
        scores, _ = compare(args.rtk[i], list(groups.values()))
        summary[bag] = {key: scores[key] for key in (
            "reference_rows", "reference_gaps", "max_gap_ms", "reference_offset_s",
            "lever_imu_m", "alignment", "shared_samples")}
        for label, path in groups.items():
            summary[bag][label] = describe(path, scores["runs"][path.name], label, frames)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
