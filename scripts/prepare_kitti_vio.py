#!/usr/bin/env python3
"""Join KITTI Odometry rectified camera(s) with the matching KITTI Raw extract.

Reads the original *_extract.zip or the small OXTS-only subset produced by
fetch_kitti00_imu.py. No GPS, INS velocity or attitude is used.
The optional reference is transformed separately for evaluation.
"""
import argparse
import csv
import json
from pathlib import Path
import struct
import tempfile
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from evaluate_euroc import matrix, rotation_from_matrix


ROOT = Path(__file__).resolve().parents[1]
TRUTH = "state_groundtruth_estimate0"


def timestamps(raw, name):
    lines = raw.read(name).decode("ascii").splitlines()
    stamps = np.array(lines, dtype="datetime64[ns]")
    if not len(stamps) or np.isnat(stamps).any():
        raise ValueError(f"Invalid timestamps in {name}")
    return stamps.astype(np.int64)


def match_images(index, stamps):
    # Odometry trims some frames from the start and rounds times.txt to
    # seven significant digits. Recover the unique matching slice of the
    # untrimmed camera stream, retaining the original nanosecond clock.
    if len(index) < 2 or np.any(np.diff(index) <= 0) or np.any(np.diff(stamps) <= 0):
        raise ValueError("Expected increasing camera timestamps")
    relative = index - index[0]
    candidates = [j for j in range(len(stamps) - len(index) + 1)
                  if abs(stamps[j + len(index) - 1] - stamps[j] - relative[-1]) <= 51000
                  and np.max(np.abs(stamps[j:j + len(index)] - stamps[j] - relative)) <= 51000]
    if len(candidates) != 1:
        raise ValueError("Camera timestamps do not uniquely match this KITTI Raw drive")
    start = candidates[0]
    return start, stamps[start:start + len(index)]


def measurements(raw, prefix):
    stamps = timestamps(raw, prefix + "oxts/timestamps.txt")
    packets = {}
    for i, stamp in enumerate(stamps):
        fields = raw.read(prefix + f"oxts/data/{i:010d}.txt").split()
        # KITTI devkit: wx wy wz, ax ay az. wf wl wu and af al au are
        # resolved in a different frame. Do not subtract gravity.
        sample = tuple(float(v) for v in fields[17:20] + fields[11:14])
        if len(sample) != 6 or not np.isfinite(sample).all():
            raise ValueError(f"Invalid OXTS sample {i}")
        if stamp in packets and packets[stamp] != sample:
            raise ValueError(f"OXTS has conflicting measurements at {stamp}")
        packets[stamp] = sample
    ordered = sorted(packets.items())
    intervals = np.diff([p[0] for p in ordered])
    if not len(intervals) or not 8e6 <= np.median(intervals) <= 12e6:
        raise ValueError("Expected 100 Hz OXTS from KITTI Raw *_extract.zip")
    return ordered, len(stamps) - len(ordered), int((np.diff(stamps) < 0).sum())


def calibration(archive, date, camera, right=None):
    def read(name):
        lines = archive.read(f"{date}/calib_{name}.txt").decode("ascii").splitlines()
        return {k: np.array(v.split(), dtype=float) for line in lines if ":" in line
                for k, v in [line.split(":", 1)] if k != "calib_time"}

    def rigid(rotation, translation):
        transform = np.eye(4)
        r = rotation.reshape(3, 3)
        if (not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
                or np.linalg.det(r) < 0 or not np.isfinite(translation).all()):
            raise ValueError("Invalid KITTI rigid transform")
        # The official text matrices are rounded. Project back onto SO(3).
        transform[:3, :3] = matrix(rotation_from_matrix(r))
        transform[:3, 3] = translation
        return transform

    cam = read("cam_to_cam")
    p = cam["P_rect_00"].reshape(3, 4)
    fx, fy, cx, cy = camera["intrinsics"]
    if (not np.array_equal(cam["S_rect_00"], camera["resolution"]) or
            not np.allclose(p, [[fx, 0, cx, 0], [0, fy, cy, 0], [0, 0, 1, 0]], atol=1e-5)):
        raise ValueError("Rectified cam0 calibration does not match the Odometry images")
    extrinsic = rigid(cam["R_rect_00"], np.zeros(3))
    for name in ("velo_to_cam", "imu_to_velo"):
        data = read(name)
        extrinsic = extrinsic @ rigid(data["R"], data["T"])
    baseline = None
    if right is not None:
        # P_rect_01 projects a point in *rectified cam0*. Both image planes
        # have already been rectified. Applying R_01 again would rotate twice.
        p1 = cam["P_rect_01"].reshape(3, 4)
        baseline = -p1[0, 3] / fx
        if (not np.isfinite(baseline) or baseline <= 0. or
                not np.array_equal(cam["S_rect_01"], camera["resolution"]) or
                right["resolution"] != camera["resolution"] or
                not np.allclose(right["intrinsics"], camera["intrinsics"], atol=1e-5) or
                not np.allclose(p1[:, :3], p[:, :3], atol=1.e-5) or
                not np.allclose(p1[1:, 3], 0., atol=1.e-5)):
            raise ValueError("Invalid rectified cam1 projection or baseline")
    return extrinsic, baseline


def sensor_pose(transform):
    values = ", ".join(f"{v:.16g}" for v in transform.ravel())
    return f"T_BS:\n  rows: 4\n  cols: 4\n  data: [{values}]\n"


def csv_rows(path):
    with path.open(newline="") as f:
        return [r for r in csv.reader(f) if r and not r[0].startswith("#")]


def convert_truth(source, target, original, stamps, camera_from_body):
    rows = csv_rows(source / TRUTH / "data.csv")
    if not np.array_equal([int(r[0]) for r in rows], original):
        raise ValueError("Odometry reference and left image timestamps differ")
    poses = np.array([r[1:8] for r in rows], dtype=float)
    rotations = matrix(Rotation.from_quat(poses[:, [4, 5, 6, 3]]))
    # T_world_body = T_world_cam0 * T_cam0_body. Include the lever arm.
    xyz = poses[:, :3] + rotations @ camera_from_body[:3, 3]
    q = rotation_from_matrix(rotations @ camera_from_body[:3, :3]).as_quat()
    (target / TRUTH).mkdir()
    (target / TRUTH / "sensor.yaml").write_text(sensor_pose(np.eye(4)))
    with (target / TRUTH / "data.csv").open("w") as f:
        f.write("#timestamp,p_x,p_y,p_z,q_w,q_x,q_y,q_z\n")
        csv.writer(f, lineterminator="\n").writerows(
            (t, *p, w, x, y, z) for t, p, (x, y, z, w) in zip(stamps, xyz, q))


def read_camera(cam, images):
    images = (images or cam / "data").resolve(strict=True)
    camera = yaml.safe_load((cam / "sensor.yaml").read_text())
    rows = csv_rows(cam / "data.csv")
    for _, name in rows:
        if not name or Path(name).name != name:
            raise ValueError(f"Invalid {cam.name} filename: {name}")
        with (images / name).open("rb") as stream:
            header = stream.read(26)
        if (header[:8] != b"\x89PNG\r\n\x1a\n" or len(header) != 26 or
                struct.unpack(">IIBB", header[16:26]) != (*camera["resolution"], 8, 0)):
            raise ValueError(f"Expected KITTI rectified {cam.name} grayscale PNG: {images / name}")
    return camera, rows, images


def write_camera(cam, sensor, stamps, body_from_camera):
    camera, rows, images = sensor
    cam.mkdir(parents=True)
    (cam / "data").symlink_to(images, target_is_directory=True)
    (cam / "sensor.yaml").write_text(
        "sensor_type: camera\ncamera_model: pinhole\ndistortion_model: radial-tangential\n"
        f"resolution: {camera['resolution']}\nintrinsics: {camera['intrinsics']}\n"
        "distortion_coefficients: [0, 0, 0, 0]\n" + sensor_pose(body_from_camera))
    with (cam / "data.csv").open("w") as f:
        f.write("#timestamp [ns],filename\n")
        csv.writer(f, lineterminator="\n").writerows((t, r[1]) for t, r in zip(stamps, rows))


def prepare(source, raw_path, calib_path, output, images=None, reference=True, *,
            stereo=False, right_images=None, add_right=False):
    if add_right:
        if not (output / "cam0").is_dir() or not (output / "imu0").is_dir():
            raise ValueError("--add-right requires an existing KITTI VIO adapter")
        if (output / "cam1").exists() or (output / "cam1").is_symlink():
            raise FileExistsError(f"cam1 already exists in {output}")
        images = images or output / "cam0/data"
    elif output.exists() or output.is_symlink():
        raise FileExistsError(f"Use a new adapter directory: {output}")
    left = read_camera(source / "cam0", images)
    camera, rows, images = left
    index = np.array([int(r[0]) for r in rows], dtype=np.int64)
    right = None
    if stereo or add_right or right_images is not None:
        right = read_camera(source / "cam1", right_images)
        if images.samefile(right[2]):
            raise ValueError("cam1 requires an independent right image directory")
        if not np.array_equal(index, [int(r[0]) for r in right[1]]):
            raise ValueError("cam0 and cam1 exposure timestamps differ")
    with ZipFile(raw_path) as raw, ZipFile(calib_path) as calib:
        roots = [p[:-len("oxts/timestamps.txt")] for p in raw.namelist()
                 if p.endswith("_extract/oxts/timestamps.txt")]
        if len(roots) != 1:
            raise ValueError("Expected a single 100 Hz KITTI Raw *_extract.zip drive")
        prefix = roots[0]
        start, stamps = match_images(index, timestamps(raw, prefix + "image_00/timestamps.txt"))
        camera_from_body, baseline = calibration(
            calib, prefix.split("/")[0], camera, right[0] if right else None)
        packets, duplicates, inversions = measurements(raw, prefix)
    if packets[0][0] > stamps[0] or packets[-1][0] < stamps[-1]:
        raise ValueError("OXTS does not span the camera sequence")
    gaps = [[int(a), int(b)] for (a, _), (b, _) in zip(packets, packets[1:]) if b - a > 20000000]
    stats = dict(drive=prefix.rstrip("/"), frames=len(rows), raw_first_frame=start,
                 imu_packets=len(packets), duplicates=duplicates, inversions=inversions,
                 gaps_over_20ms_ns=gaps, reference=reference)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "mav0"
        body_from_left = np.linalg.inv(camera_from_body)
        write_camera(target / "cam0", left, stamps, body_from_left)
        if right:
            left_from_right = np.eye(4)
            left_from_right[0, 3] = baseline
            write_camera(target / "cam1", right, stamps, body_from_left @ left_from_right)
            stats["stereo_baseline_m"] = float(baseline)
        (target / "imu0").mkdir()
        (target / "imu0/sensor.yaml").write_text(
            "sensor_type: imu\nrate_hz: 100\n" + sensor_pose(np.eye(4)) +
            "# Engineering noise assumptions, not factory calibration.\n"
            "gyroscope_noise_density: 0.0004\ngyroscope_random_walk: 0.00002\n"
            "accelerometer_noise_density: 0.02\naccelerometer_random_walk: 0.002\n")
        with (target / "imu0/data.csv").open("w") as f:
            f.write("#timestamp [ns],wx,wy,wz,ax,ay,az\n")
            csv.writer(f, lineterminator="\n").writerows((t, *v) for t, v in packets)
        if add_right:
            for name in ("cam0/data.csv", "cam0/sensor.yaml", "imu0/data.csv", "imu0/sensor.yaml"):
                if (output / name).read_bytes() != (target / name).read_bytes():
                    raise ValueError(f"Existing {name} differs from the supplied KITTI adapter")
            if not images.samefile(output / "cam0/data"):
                raise ValueError("Existing cam0 images differ")
            (target / "cam1").rename(output / "cam1")
            return stats
        if reference:
            convert_truth(source, target, index, stamps, camera_from_body)
        (target / "kitti.json").write_text(json.dumps(stats, indent=2) + "\n")
        target.rename(output)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Official *_extract.zip or OXTS subset ZIP")
    parser.add_argument("calib", type=Path, help="Official YYYY_MM_DD_calib.zip")
    parser.add_argument("output", type=Path, help="Destination mav0")
    parser.add_argument("--source", type=Path, default=ROOT / "data/adapters/kitti00/mav0",
                        help="KITTI Odometry visual adapter with cam0 index and calibration")
    parser.add_argument("--images", type=Path, help="Override cam0/data with rectified image_0")
    parser.add_argument("--right-images", type=Path, help="Use rectified image_1 and include cam1")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--stereo", action="store_true", help="Prepare both cameras, also usable in mono")
    group.add_argument("--add-right", action="store_true", help="Add only cam1 to an existing adapter")
    parser.add_argument("--no-reference", action="store_true", help="Skip reading and writing truth")
    args = parser.parse_args()
    try:
        stats = prepare(args.source, args.raw, args.calib, args.output, args.images,
                        not args.no_reference, stereo=args.stereo, right_images=args.right_images,
                        add_right=args.add_right)
    except (ValueError, KeyError, OSError, BadZipFile, yaml.YAMLError) as exc:
        parser.error(str(exc))
    cameras = "cam0 + cam1" if "stereo_baseline_m" in stats else "cam0"
    print(f"{stats['frames']} {cameras} frames, {stats['imu_packets']} IMU packets, "
          f"{stats['duplicates']} duplicates removed, {len(stats['gaps_over_20ms_ns'])} IMU gaps >20 ms")


if __name__ == "__main__":
    main()
