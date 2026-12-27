"""Measure the relative motion between the two live IMU poses enclosing each KITTI gap."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import compare_mono_vio as vio
import evaluate_euroc as euroc


def intervals(gap):
    """Last covered exposure to first covered exposure, excluding open ends."""
    edges = np.flatnonzero(gap[1:] != gap[:-1])
    if gap[0]:
        edges = edges[1:]
    if gap[-1]:
        edges = edges[:-1]
    if not len(edges):
        raise ValueError("No complete outage after initialization")
    return edges[::2], edges[1::2] + 1


def relative(p, q, start, end):
    origin = q[start].inv()
    return origin.apply(p[end] - p[start]), origin * q[end]


def check_increments(online, visual, lever, gap, scales):
    """Compare optical travel in the previous body axes, including during turns."""
    left = np.flatnonzero(gap) - 1
    left = left[left >= 0]

    def increments(poses):
        q = Rotation.from_quat(poses[:, 3:])
        center = poses[:, :3] + q.apply(lever)
        return relative(center, q, left, left + 1)

    x, u = increments(online)
    y, v = increments(visual)
    if (not np.isfinite(scales).all() or not np.isfinite(lever).all() or
            np.max(np.linalg.norm(x - scales[left + 1, None] * y, axis=1)) > 1e-6 or
            (u.inv() * v).magnitude().max() > 1e-6):
        raise ValueError("Gap odometry does not preserve the scaled optical baseline and rotation")


def compare(dataset, runs):
    camera = euroc.read_camera_times(dataset)
    mask, truth, matrices = euroc.read_truth(dataset, camera, body=True)
    if not mask.all():
        raise ValueError("Expected complete KITTI 00 reference coverage")
    reference = Rotation.from_matrix(matrices)
    bounds = None
    for run in runs:
        stamps, poses = vio.canonical(*vio.body_csv(run / "online_poses.csv", "odom_from_body_"),
                                      camera)
        first = len(camera) - len(stamps)
        if not np.array_equal(stamps, camera[first:]):
            raise ValueError(f"Missing live camera poses in {run}")
        visual_times, visual = vio.canonical(
            *vio.body_csv(run / "online_poses.csv", "map_from_body_"), camera)
        with (run / "vislam.csv").open() as stream:
            live = [r for r in csv.DictReader(stream) if int(r["timestamp_ns"]) >= stamps[0]]
        if (not np.array_equal(stamps, visual_times) or
                not np.array_equal(stamps, [int(r["timestamp_ns"]) for r in live])):
            raise ValueError(f"Missing VI updates in {run}")
        gap = np.array([r["status"] == "imu_gap" for r in live])
        lever = np.array([[float(r["tbc_" + k]) for k in "xyz"] for r in live])
        start, end = intervals(gap)
        frames = np.column_stack((start, end)) + first
        if bounds is not None and not np.array_equal(bounds, frames):
            raise ValueError(f"Gap endpoints differ in {run}")
        bounds = frames
        a, b = relative(poses[:, :3], Rotation.from_quat(poses[:, 3:]), start, end)
        x, y = relative(truth, reference, start + first, end + first)
        distance = np.linalg.norm(a - x, axis=1)
        angle = np.rad2deg((y.inv() * b).magnitude())
        scales = {}
        if (run / "visual_gap.csv").is_file():
            with (run / "visual_gap.csv").open() as stream:
                rows = [(int(r["timestamp_ns"]), float(r["increment_scale"]))
                        for r in csv.DictReader(stream)]
            if not np.array_equal([t for t, _ in rows], stamps[gap]):
                raise ValueError(f"Scale log does not match IMU gaps in {run}")
            scales = dict(rows)
        ratios = np.array([scales.get(t, 1.) for t in stamps])
        check_increments(poses, visual, lever, gap, ratios)
        # The first recovered pose also uses the next IMU edge. Stop one
        # exposure earlier to isolate the visual bridge on identical pixels.
        expected, _ = relative(truth, reference, start + first, end - 1 + first)
        bridge = []
        for stream in (visual, poses):
            travel, _ = relative(stream[:, :3], Rotation.from_quat(stream[:, 3:]), start, end - 1)
            bridge.append(np.linalg.norm(travel - expected, axis=1))
        for i, (left, right) in enumerate(zip(start, end)):
            values = ratios[left + 1:right]
            yield [run.parent.name, run.name, left + first, right + first,
                   round((stamps[right] - stamps[left]) * 1e-9, 6),
                   round(np.linalg.norm(x[i]), 6), round(distance[i], 6), round(angle[i], 6),
                   sum(v != 1. for v in values), round(values[0], 6),
                   round(bridge[0][i], 6), round(bridge[1][i], 6)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["profile", "run", "start", "end", "duration_s", "reference_m",
                     "translation_error_m", "rotation_error_deg", "scaled_frames", "first_scale",
                     "visual_to_last_gap_error_m", "online_to_last_gap_error_m"])
    writer.writerows(compare(args.dataset, args.runs))
