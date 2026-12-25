#!/usr/bin/env python3
"""Make deterministic EuRoC or TUM VI camera outages and score the published body poses.

The IMU is never altered. No measurement is removed from the input timeline.
The masked directory has no ground truth. Supply the original data for scoring.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import compare_mono_vio as vio
import evaluate_euroc as euroc
from prepare_orbslam3_euroc import image_stamps


def prepare(dataset, output, starts, count):
    # A frame index always refers to the original cam0 clock. Reject asymmetric
    # pairs inside the test interval rather than quietly changing its duration.
    camera = image_stamps(dataset, False)
    stereo = (dataset / "cam1").exists()
    pairs = set(image_stamps(dataset, True)) if stereo else set(camera)
    if count <= 0 or not starts:
        raise ValueError("Specify positive outage lengths and at least one interval")
    omitted = set()
    previous = -1
    for first in sorted(starts):
        after = first + count
        if first < 1 or after >= len(camera) or first <= previous:
            raise ValueError("Each outage requires a clear frame before and after")
        if not set(camera[first - 1:after + 1]) <= pairs:
            raise ValueError("Missing a stereo exposure in the test interval")
        omitted.update(camera[first:after])
        previous = after
    output.mkdir(parents=True)
    (output / "imu0").symlink_to((dataset / "imu0").resolve(strict=True))
    for name in ("cam0", "cam1") if stereo else ("cam0",):
        source, target = dataset / name, output / name
        (target / "data").mkdir(parents=True)
        for file in ("sensor.yaml", "data.csv"):
            (target / file).symlink_to((source / file).resolve(strict=True))
        # Keep each raw camera's own exposure times, including on dark frames.
        exposure = source / "exposure.csv"
        if exposure.is_file():
            (target / exposure.name).symlink_to(exposure.resolve(strict=True))
        with (source / "data.csv").open() as stream:
            for row in csv.reader(stream):
                if not row or row[0].startswith("#"):
                    continue
                stamp = int(row[0])
                image = source / "data" / f"{stamp}.png"
                path = target / "data" / image.name
                if stamp not in omitted:
                    path.symlink_to(image.resolve(strict=True))
                    continue
                reference = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
                if reference is None or not cv2.imwrite(str(path), np.zeros_like(reference)):
                    raise IOError(f"Cannot mask {image}")
    spec = dict(camera="cam0", starts=sorted(starts), length=count,
                masked_ns=sorted(omitted))
    (output / "blackout.json").write_text(json.dumps(spec, indent=2) + "\n")
    return spec


def by_stamp(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    indexed = {int(row["timestamp_ns"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate timestamp in {path}")
    return indexed


def displacement_error(positions, quaternions, truth, rotations):
    # Relative to the last clear observation. The world gauge cancels out.
    local = Rotation.from_quat(quaternions[0]).inv().apply(positions[1:] - positions[0])
    actual = (truth[1:] - truth[0]) @ rotations[0]
    return 100. * np.linalg.norm(local - actual, axis=1)


def score(dataset, spec, run, asynchronous=False):
    camera = image_stamps(dataset, False)
    manifest = json.loads((run / "run.json").read_text())
    inputs = image_stamps(dataset, manifest["mode"] == "stereo")
    if not manifest["completed"] or manifest["frames"] != len(inputs):
        raise ValueError(f"Incomplete input in {run}")
    count = spec["length"]
    if sorted(t for i in spec["starts"] for t in camera[i:i + count]) != spec["masked_ns"]:
        raise ValueError("The blackout schedule belongs to a different dataset")
    stamps, body = vio.body_csv(run / "online_poses.csv", "odom_from_body_")
    if np.any(np.diff(stamps) <= 0):
        raise ValueError("Invalid camera output times")
    vi = by_stamp(run / "vislam.csv")
    tracker = by_stamp(run / "online_odometry.csv")
    packets = by_stamp(run / "imu_odometry.csv")
    imu = np.asarray(list(packets), dtype=np.int64)
    if len(imu) < 2 or np.any(np.diff(imu) <= 0):
        raise ValueError("Invalid IMU output times")
    dt = np.median(np.diff(imu))
    cuts = (np.diff(imu) > 1.5 * dt) | (np.diff([int(packets[t]["segment"]) for t in imu]) != 0)
    valid, p_gt, r_gt = euroc.read_truth(dataset, imu, body=True)
    ref = euroc.reference_segments(dataset, imu[valid])
    slots = np.cumsum(valid) - 1
    mask, xyz, matrices = euroc.read_truth(dataset, stamps, body=True)
    segments = euroc.reference_segments(dataset, stamps[mask])
    native = vio.score(stamps[mask], body[mask], xyz, matrices, segments)
    results = []
    for first in spec["starts"]:
        times = camera[first - 1:first + count + 1]
        index = np.searchsorted(stamps, times)
        if (index.max() >= len(stamps) or not np.array_equal(stamps[index], times)
                or not mask[index].all() or not all(t in vi and t in tracker for t in times)):
            raise ValueError(f"Missing exposure or ground truth near frame {first}")
        selected = body[index]
        j = np.cumsum(mask)[index] - 1
        if segments[j[0]] != segments[j[-1]]:
            raise ValueError(f"Ground truth discontinuity near frame {first}")
        error = displacement_error(selected[:, :3], selected[:, 3:], xyz[j], matrices[j])
        query = np.array([t + int(vi[t]["offset_ns"]) for t in times], dtype=np.int64)
        idx, offsets, matched = vio.nearest_packets(imu, query, cuts, asynchronous)
        if not np.all(matched) or np.any(np.diff(idx) <= 0):
            raise ValueError(f"No unique IMU packet near frame {first}")
        span = imu[idx[0]:idx[-1] + 1]
        segment_count = len({packets[t]["segment"] for t in span})
        indices = np.arange(idx[0], idx[-1] + 1)
        gt = slots[indices]
        if not valid[indices].all() or ref[gt[0]] != ref[gt[-1]]:
            raise ValueError(f"Missing IMU reference poses near frame {first}")
        packet_pos = np.array([[float(packets[t]["p" + k]) for k in "xyz"] for t in span])
        quat = np.array([[float(packets[t]["q" + k]) for k in "xyzw"] for t in span])
        packet_error = displacement_error(packet_pos, quat, p_gt[gt], r_gt[gt])
        pos = packet_pos[idx - idx[0]]
        gap_cm = 100. * np.linalg.norm(pos - selected[:, :3], axis=1)
        blank = times[1:-1]
        results.append(dict(
            first=first, frames=count, before_ns=times[0], after_ns=times[-1],
            blind_updates=sum(vi[t]["status"] == "imu_bridge" for t in blank),
            visual_observations=sum(int(tracker[t]["observations"]) for t in blank),
            recovered=vi[times[-1]]["status"],
            recovery_observations=int(tracker[times[-1]]["observations"]),
            segments=segment_count, packet_gaps=int((np.diff(span) > 1.5 * dt).sum()),
            max_match_ms=float(offsets.max() * 1.e-6),
            max_packet_ms=float(np.diff(span).max() * 1.e-6),
            peak_packet_error_cm=float(packet_error[:-1].max()),
            peak_position_error_cm=float(error[:-1].max()),
            recovery_error_cm=float(error[-1]), peak_imu_minus_odom_cm=float(gap_cm[1:-1].max())))
    return dict(mode=manifest["mode"], exposures=len(inputs), samples=int(mask.sum()),
                ate_cm=native["ate_cm"], outages=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    for mode in ("prepare", "score"):
        cli = sub.add_parser(mode)
        cli.add_argument("dataset", type=Path, help="Original EuRoC or TUM VI mav0 directory")
        cli.add_argument("masked", type=Path, help="Separate image and IMU directory")
        if mode == "prepare":
            cli.add_argument("--starts", type=int, nargs="+", required=True,
                             help="Zero-based cam0 indices")
            cli.add_argument("--length", type=int, required=True, help="Frames per outage")
        else:
            cli.add_argument("--tum-vi", action="store_true",
                             help="Match the closest IMU packet within a continuous interval")
            cli.add_argument("run", type=Path, help="Tiger run using the masked inputs")
    args = parser.parse_args()
    if args.task == "prepare":
        result = prepare(args.dataset, args.masked, args.starts, args.length)
    else:
        spec = json.loads((args.masked / "blackout.json").read_text())
        result = score(args.dataset, spec, args.run, args.tum_vi)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
