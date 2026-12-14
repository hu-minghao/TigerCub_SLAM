#!/usr/bin/env python3
"""Convert a TARS worldcode episode into a stereo folder dataset for TigerCub SLAM.

Worldcode layout (produced by the data platform):

    worldcode_<alias>_<YYYY-MM-DD-HH-MM-SS>_.../
    └── datacore_data/
        ├── <channel>.mp4 / <channel>_960.mp4 / <channel>_480.mp4
        ├── <channel>_960.json      # per-frame index, frame_timestamps_ns
        └── ...

This script:

1. Decodes a left/right camera pair into `left/` and `right/` PNG folders.
2. Writes `stereo.csv` from the left camera's per-frame timestamps.
3. Fetches the official calibration YAML (or reuses `--calib-yaml`) and writes
   `stereo.yaml` for `tiger_vslam --calibration`.

Camera pairs (`--pair`):

    fpv         mipi-fpv-left-camera   / mipi-fpv-right-camera
    left-hand   camera-rtsp-ll-hand    / camera-rtsp-lr-hand
    right-hand  camera-rtsp-rl-hand    / camera-rtsp-rr-hand

The calibration API is the one documented in the Feishu wiki
"标定文件查询接口说明" (POST /api/v1/device/resource/file/calib).

Example:

    python3 scripts/prepare_worldcode_stereo.py \
      --worldcode /home/tars/hmh/data/oss/worldcode_ISuit-V3-01350F61_2026-10-28-15-23-14_0_vlta_reorg_sample_1-0 \
      --out /home/tars/hmh/data/vslam/isuit_v3_01350f61_fpv_960 \
      --pair fpv --scale 0.5
"""

import argparse
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import yaml

CALIB_ENDPOINT = "https://open.tars-ai.com/api/v1/device/resource/file/calib"
# Shared internal read-only token published in the wiki page above.
CALIB_TOKEN = ("c8f7b130-43a6-4eb2-904e-84a70ea9e5d2-"
               "4fc1d8f6e0ac0c5c6e1e7aa3f2bc3d9d")

PAIRS = {
    "fpv": ("mipi-fpv-left-camera", "mipi-fpv-right-camera"),
    "left-hand": ("camera-rtsp-ll-hand", "camera-rtsp-lr-hand"),
    "right-hand": ("camera-rtsp-rl-hand", "camera-rtsp-rr-hand"),
}


def parse_worldcode_name(path: Path):
    """Extract device serial number and capture date from the directory name."""
    name = path.name
    alias = name.split("_", 2)[1] if name.count("_") >= 2 else ""
    date = re.search(r"(\d{4}-\d{2}-\d{2})", name)
    sn = alias.split("-")[-1].upper() if alias else ""
    if not re.fullmatch(r"[0-9A-F]{8}", sn):
        raise SystemExit(f"Cannot derive device sn from worldcode name: {name}")
    if not date:
        raise SystemExit(f"Cannot derive capture date from worldcode name: {name}")
    return sn, date.group(1).replace("-", "")


def fetch_calibration_yaml(sn: str, date: str, token: str) -> dict:
    payload = json.dumps(
        {"sn": sn, "name": "", "date": date, "resourceType": "calibration"}
    ).encode()
    request = urllib.request.Request(
        CALIB_ENDPOINT,
        data=payload,
        headers={"X-Internal-Token": token, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        body = json.loads(response.read())
    if body.get("code") != 200 or not body.get("data"):
        raise SystemExit(f"Calibration lookup failed: {body.get('msg') or body}")
    entry = body["data"]
    url = entry.get("openStorageUrl") or entry["storageUrl"]
    print(f"[calib] sn={sn} date={date} calibrateDate={entry.get('calibrateDate')}")
    with urllib.request.urlopen(url, timeout=60) as response:
        return yaml.safe_load(response.read())


def quaternion_wxyz_to_matrix(q):
    w, x, y, z = q
    norm = w * w + x * x + y * y + z * z
    return np.array(
        [
            [1 - 2 * (y * y + z * z) / norm, 2 * (x * y - z * w) / norm,
             2 * (x * z + y * w) / norm],
            [2 * (x * y + z * w) / norm, 1 - 2 * (x * x + z * z) / norm,
             2 * (y * z - x * w) / norm],
            [2 * (x * z - y * w) / norm, 2 * (y * z + x * w) / norm,
             1 - 2 * (x * x + y * y) / norm],
        ]
    )


def extrinsic(calibration: dict) -> np.ndarray:
    """Build T_parent_from_cam from a worldcode Ext block (quaternion-wxyz)."""
    transform = np.eye(4)
    ext = calibration.get("Ext") or {}
    transform[:3, :3] = quaternion_wxyz_to_matrix(ext["Rotation"])
    transform[:3, 3] = ext["Translation"]
    return transform


def body_from_camera(cameras: dict, camera_name: str, body_name: str) -> np.ndarray:
    """Compose Ext entries along the ParentName chain from camera to body frame."""
    transform = np.eye(4)
    current = camera_name
    for _ in range(16):
        if current == body_name:
            return transform
        calibration = cameras[current]
        parent = calibration.get("ParentName")
        if not parent or parent not in cameras:
            raise SystemExit(
                f"Camera {camera_name} has no calibration chain to {body_name}"
            )
        transform = extrinsic(calibration) @ transform
        current = parent
    raise SystemExit(f"Calibration parent chain cycle at {camera_name}")


def pick_video(datacore: Path, channel: str, want_width: int):
    """Choose the encoded variant whose width matches the requested scale."""
    candidates = []
    for path in sorted(datacore.glob(f"{channel}*.mp4")):
        suffix = path.stem[len(channel):]
        sidecar = datacore / f"{path.stem}.json"
        if not sidecar.exists():
            continue
        frames = json.loads(sidecar.read_text())
        width = frames[0]["width"] if frames else 0
        candidates.append((abs(width - want_width), suffix, path, frames))
    if not candidates:
        raise SystemExit(f"No video+index pair found for channel {channel}")
    return min(candidates, key=lambda item: item[0])[2:]


def write_mav0(out: Path, stereo: dict, timestamps, gt_tum):
    """Write a EuRoC-style mav0/ layout so `--euroc-dir` runs show truth.

    cam0 T_BS is identity: the body frame is defined as the left camera, which
    is also the coordinate frame of the exported trajectory and of the mocap
    camera-center truth. Images are symlinked to the prepared folders.
    """
    mav0 = out / "mav0"
    for side, key, folder in (("cam0", "cam0", "left"), ("cam1", "cam1", "right")):
        directory = mav0 / side
        (directory / "data").mkdir(parents=True, exist_ok=True)
        camera = stereo[key]
        transform = np.eye(4) if side == "cam0" else np.array(
            stereo["T_body_from_cam1"], dtype=float)
        # EuRoC sensor.yaml is parsed with a plain bracket search, so keep the
        # numeric arrays on one line instead of YAML block style.
        def inline(values):
            return "[" + ", ".join(repr(float(v)) for v in values) + "]"

        with open(directory / "sensor.yaml", "w") as stream:
            stream.write("camera_model: pinhole\n")
            stream.write("distortion_model: equidistant\n")
            stream.write(f"intrinsics: {inline(camera['intrinsics'])}\n")
            stream.write(
                f"distortion_coefficients: {inline(camera['distortion'])}\n")
            stream.write(f"resolution: {inline(camera['resolution'])}\n")
            stream.write(f"T_BS:\n  data: {inline(transform.reshape(-1))}\n")
        with open(directory / "data.csv", "w") as stream:
            stream.write("#timestamp [ns],filename\n")
            for index, stamp in enumerate(timestamps):
                stream.write(f"{stamp},{index:06d}.png\n")
        link = directory / "data"
        existing = link.resolve() if link.is_symlink() else None
        if existing != (out / folder).resolve():
            if link.is_symlink() or link.is_dir():
                if link.is_symlink():
                    link.unlink()
                else:
                    for stale in link.iterdir():
                        stale.unlink()
                    link.rmdir()
            link.symlink_to((out / folder).resolve())
    if gt_tum is None:
        return None
    truth_dir = mav0 / "state_groundtruth_estimate0"
    truth_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for line in Path(gt_tum).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        values = [float(v) for v in line.split()]
        if len(values) != 8:
            raise SystemExit(f"Invalid ground-truth TUM row: {line}")
        stamp_ns = int(round(values[0] * 1e9))
        position = values[1:4]
        # The mocap truth follows the TUM order (qx, qy, qz, qw); the EuRoC
        # mav0 data.csv columns are q_RS_w, q_RS_x, q_RS_y, q_RS_z.
        qx, qy, qz, qw = values[4:8]
        rows.append((stamp_ns, position + [qw, qx, qy, qz]))
    if len(rows) < 2:
        raise SystemExit(f"Ground truth has fewer than two poses: {gt_tum}")
    with open(truth_dir / "data.csv", "w") as stream:
        stream.write(
            "#timestamp [ns],p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],"
            "q_RS_w [],q_RS_x [],q_RS_y [],q_RS_z []\n")
        for stamp_ns, pose in rows:
            stream.write(f"{stamp_ns}," +
                         ",".join(repr(float(v)) for v in pose) + "\n")
    print(f"[truth] {len(rows)} poses -> {truth_dir / 'data.csv'}")
    return mav0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worldcode", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pair", choices=sorted(PAIRS), default="fpv")
    parser.add_argument(
        "--scale", type=float, default=0.5,
        help="image scale relative to the calibrated resolution (default 0.5)",
    )
    parser.add_argument("--sn", help="override device serial number")
    parser.add_argument("--date", help="override query date (yyyyMMdd)")
    parser.add_argument(
        "--calib-yaml",
        type=Path,
        help="use an already downloaded calibration YAML instead of the API",
    )
    parser.add_argument("--internal-token", default=CALIB_TOKEN)
    parser.add_argument(
        "--gt-tum",
        type=Path,
        help="mocap ground-truth TUM file (t x y z qx qy qz qw). When set, a "
             "mav0/ layout with state_groundtruth_estimate0 is also written so "
             "the GUI can draw the reference trajectory and live RPE/ATE",
    )
    parser.add_argument("--max-frames", type=int, default=0,
                        help="keep only the first N frame pairs (0 = all)")
    parser.add_argument("--keep-frames", action="store_true",
                        help="reuse frames already present in the output folders")
    args = parser.parse_args()

    datacore = args.worldcode / "datacore_data"
    if not datacore.is_dir():
        raise SystemExit(f"Missing {datacore}")
    left_channel, right_channel = PAIRS[args.pair]

    if args.calib_yaml:
        calibration = yaml.safe_load(args.calib_yaml.read_text())
    else:
        sn = args.sn or parse_worldcode_name(args.worldcode)[0]
        date = args.date or parse_worldcode_name(args.worldcode)[1]
        calibration = fetch_calibration_yaml(sn, date, args.internal_token)

    cameras = {
        entry["name"]: entry["calibration"]
        for entry in calibration["sensors"]["camera"]
    }
    for channel in (left_channel, right_channel):
        if channel not in cameras:
            raise SystemExit(f"Calibration has no camera {channel}")

    left_size = cameras[left_channel]["ImageSize"]
    want_width = int(round(left_size[0] * args.scale))
    left_video, left_frames = pick_video(datacore, left_channel, want_width)
    right_video, right_frames = pick_video(datacore, right_channel, want_width)
    frame_count = min(len(left_frames), len(right_frames))
    if args.max_frames > 0:
        frame_count = min(frame_count, args.max_frames)
    timestamps = [f["frame_timestamps_ns"] for f in left_frames[:frame_count]]

    width, height = left_frames[0]["width"], left_frames[0]["height"]
    if (right_frames[0]["width"], right_frames[0]["height"]) != (width, height):
        raise SystemExit("Left and right videos have different resolutions")
    scale = width / left_size[0]
    print(f"[video] {left_video.name} + {right_video.name}: {frame_count} frames "
          f"{width}x{height}")

    args.out.mkdir(parents=True, exist_ok=True)
    left_dir, right_dir = args.out / "left", args.out / "right"
    for source, target in ((left_video, left_dir), (right_video, right_dir)):
        target.mkdir(exist_ok=True)
        existing = len(list(target.glob("*.png")))
        if args.keep_frames and existing == frame_count:
            print(f"[frames] reuse {existing} images in {target}")
            continue
        for stale in target.glob("*.png"):
            stale.unlink()
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i",
                   str(source), "-vf", "format=gray", "-vsync", "0"]
        if args.max_frames > 0:
            command += ["-frames:v", str(args.max_frames)]
        command += ["-start_number", "0", str(target / "%06d.png")]
        subprocess.run(command, check=True)
        extracted = len(list(target.glob("*.png")))
        if extracted < frame_count:
            raise SystemExit(
                f"Decoded {extracted} frames from {source}, expected {frame_count}")
        print(f"[frames] {extracted} images -> {target}")

    with open(args.out / "stereo.csv", "w") as stream:
        stream.write("timestamp_ns,filename\n")
        for index, stamp in enumerate(timestamps):
            stream.write(f"{stamp},{index:06d}.png\n")

    def camera_entry(channel):
        calibration_entry = cameras[channel]
        matrix = np.array(calibration_entry["IntMat"]).reshape(3, 3) * scale
        return {
            "model": "equidistant",
            "resolution": [width, height],
            "intrinsics": [float(matrix[0, 0]), float(matrix[1, 1]),
                           float(matrix[0, 2]), float(matrix[1, 2])],
            "distortion": [float(value) for value in calibration_entry["DistCoeff"]],
        }

    body_left = body_from_camera(cameras, left_channel, left_channel)
    body_right = body_from_camera(cameras, right_channel, left_channel)
    baseline = np.linalg.norm(body_right[:3, 3] - body_left[:3, 3])
    stereo = {
        "version": 1,
        "image_mode": "raw",
        "cam0": camera_entry(left_channel),
        "cam1": camera_entry(right_channel),
        "T_body_from_cam0": body_left.tolist(),
        "T_body_from_cam1": body_right.tolist(),
    }
    with open(args.out / "stereo.yaml", "w") as stream:
        yaml.safe_dump(stereo, stream, sort_keys=False)

    if not args.calib_yaml:
        with open(args.out / "calibration_official.yaml", "w") as stream:
            yaml.safe_dump(calibration, stream, sort_keys=False)

    mav0 = write_mav0(args.out, stereo, timestamps, args.gt_tum)

    print(f"[calib] baseline {baseline * 1000:.1f} mm, image {width}x{height}")
    print(f"[done] dataset ready: {args.out}")
    print(f"       run: ./build/extras/tiger_vslam --calibration "
          f"{args.out}/stereo.yaml --left-dir {args.out}/left --right-dir "
          f"{args.out}/right --timestamps {args.out}/stereo.csv --image-mode raw "
          f"--anchor-tracking --stereo-cycle --gui --autoplay")
    if mav0 is not None:
        print(f"       gui with truth: ./build/extras/tiger_vslam --euroc-dir "
              f"{mav0} --image-mode raw --anchor-tracking --stereo-cycle "
              f"--gui --autoplay --output {args.out}/gui_online")
    return 0


if __name__ == "__main__":
    sys.exit(main())
