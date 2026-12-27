"""Diagnose historical position corrections on fixed-clock KITTI 00 outputs.

This is an offline sensitivity check. The graph, velocity, orientation and loop
transform stay fixed. It cannot predict a new closed-loop tracking result.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import compare_mono_vio as vio
import evaluate_euroc as euroc


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def clock(rows, key="timestamp_ns"):
    return np.array([int(r[key]) for r in rows], dtype=np.int64)


def vectors(rows, prefix):
    return np.array([[float(r[prefix + axis]) for axis in "xyz"] for r in rows])


def check(dataset, run, start, end):
    meta = json.loads((run / "run.json").read_text())
    if meta["estimate_time_offset"] or not meta["completed"] or meta["gnss_mode"] != "off":
        raise ValueError("Expected a complete fixed-clock run without GNSS")
    camera = euroc.read_camera_times(dataset)
    t, online = vio.canonical(*vio.body_csv(run / "online_poses.csv", "odom_from_body_"), camera)
    stamps, raw = vio.canonical(*vio.body_csv(run / "metric_loop_raw.csv", "odom_from_body_"), camera)
    first = len(camera) - len(t)
    if not np.array_equal(stamps, t) or not np.array_equal(camera[first:], t):
        raise ValueError("Incomplete or mismatched inputs")
    if not first <= start < end < len(camera):
        raise ValueError("Check the requested frame numbers")

    poses = Rotation.from_quat(raw[:, 3:])
    loops = Rotation.from_quat(online[:, 3:]) * poses.inv()
    times = t + round(meta["camera_imu_offset_s"] * 1e9)
    history = {int(r["frame"]): r for r in read(run / "metric_history.csv")}
    missing = {int(r["timestamp_ns"]) for r in read(run / "vislam.csv") if r["status"] == "imu_gap"}
    packets = read(run / "imu_odometry.csv")
    packet_times, anchors = clock(packets), clock(packets, "last_update_ns")
    if np.any(np.diff(anchors) < 0) or np.any(np.diff(packet_times) <= 0):
        raise ValueError("Out-of-order odometry")
    positions, velocities = vectors(packets, "p"), vectors(packets, "v")
    differences = []
    offsets = np.zeros_like(raw[:, :3])
    measured = np.zeros_like(offsets)
    base = np.zeros(3)
    for i in range(1, len(t)):
        row = history.get(first + i)
        if t[i] in missing or t[i - 1] in missing or not row or not row["correction_m"]:
            # A segment cut changes the origin and never carries an IMU constraint.
            base = offsets[i - 1].copy()
            offsets[i] = base
            continue
        left, right = np.searchsorted(anchors, times[i - 1:i + 1])
        if left == right or anchors[left] != times[i - 1]:
            raise ValueError(f"Missing odometry anchor at frame {first + i - 1}")
        j = min(max(left, np.searchsorted(packet_times, times[i])), right - 1)
        if j > left and abs(packet_times[j - 1] - times[i]) < abs(packet_times[j] - times[i]):
            j -= 1
        dt = (times[i] - packet_times[j]) * 1e-9
        if abs(dt) > .13:
            raise ValueError(f"No nearby anchored packet at frame {first + i}")
        prediction = positions[j] + dt * velocities[j] - online[i - 1, :3]
        delta = raw[i, :3] - raw[i - 1, :3] - loops[i - 1].inv().apply(prediction)
        innovation, applied = float(row["innovation_m"]), float(row["correction_m"])
        norm = np.linalg.norm(delta)
        differences.append(abs(norm - applied))
        axis = delta / max(norm, 1e-9)
        measured[i] = applied * axis

        # Reconstruct the unsmoothed target along the measured correction.
        # Only the hypothetical output changes. At low speed use the original cap.
        speed = np.linalg.norm(velocities[j])
        elapsed = min(.125, (times[i] - times[i - 1]) * 1e-9)
        limit = applied if innovation > applied + 1e-7 else max(
            applied, elapsed * np.clip(.06 * speed, .1, 1.))
        step = innovation * axis - (offsets[i - 1] - base)
        step *= min(1., limit / max(1e-12, np.linalg.norm(step)))
        if speed > 1.5:
            side = np.cross([0., 0., 1.], poses[i].apply([1., 0., 0.]))
            side /= np.linalg.norm(side)
            lateral = side @ step
            step += side * (np.clip(lateral, -.5 * limit, .5 * limit) - lateral)
        offsets[i] = offsets[i - 1] + step - measured[i]

    if not differences or max(differences) > .002:
        raise ValueError("Packet extrapolation does not reproduce the observed corrections")
    mask, truth, _ = euroc.read_truth(dataset, t, body=True)
    if not mask.all():
        raise ValueError("Expected complete reference coverage")

    def ate(p):
        fitted, _ = euroc.trajectory_alignment(p, truth, False)
        return float(np.sqrt(np.mean(np.sum((fitted - truth)**2, axis=1))))

    delta = measured[start - first + 1:end - first + 1].sum(axis=0)
    return dict(checked=len(differences), max_difference_mm=1000 * max(differences),
                correction_in_start_body_m=poses[start - first].inv().apply(delta).tolist(),
                online_ate_m=ate(online[:, :3]),
                simulated_ate_m=ate(online[:, :3] + loops.apply(offsets)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.dataset, args.run, args.start, args.end), indent=2))
