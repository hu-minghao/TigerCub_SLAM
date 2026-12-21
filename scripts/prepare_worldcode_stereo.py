#!/usr/bin/env python3
"""Convert a TARS worldcode episode into a stereo folder dataset for TigerCub SLAM.

Worldcode layout (produced by the data platform):

    worldcode_<alias>_<YYYY-MM-DD-HH-MM-SS>_.../
    └── datacore_data/
        ├── <channel>.mp4 / <channel>_960.mp4 / <channel>_480.mp4
        ├── <channel>_960.json      # per-frame index, frame_timestamps_ns
        ├── <channel>_960.index.parquet  # same index (timestamps authoritative)
        └── ...

This script:

1. Decodes a left/right camera pair into `left/` and `right/` PNG folders.
2. Writes `stereo.csv` from the left camera's per-frame timestamps.
3. Fetches the official calibration YAML (or reuses `--calib-yaml`) and writes
   `stereo.yaml` for `tiger_vslam --calibration`.
4. Parses the pair's IMU `datacore_record/*.record` and writes `mav0/imu0`
   (data.csv + sensor.yaml with T_body_from_imu) plus rolling-shutter metadata
   (`row_delay`, `time_offset`) on cam0/cam1 and in `stereo.yaml`; pass
   `--rolling-shutter` to `tiger_vslam` to enable the RS correction.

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
import os
import re
import shutil
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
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

# Per-channel fisheye valid-area masks (full-resolution PNG, 255 = usable).
# The wrist cameras see their own gripper/wrist structure and lens vignetting
# at the image border; masking those regions keeps feature detection/tracking
# on scene texture. Shipped under config/fisheye_masks/ISuit-V3.
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MASK_DIR = REPO_ROOT / "config" / "fisheye_masks" / "ISuit-V3"
HAND_PAIRS = {"left-hand", "right-hand"}

# per-pair IMU: (record basename, calibration imu name, gyro scale, accel scale).
# fpv uses rk_fpv_imu raw counts (16.4 LSB/(deg/s), 4096 LSB/g); hand IMUs are SI.
IMUS = {
    "fpv": ("fpv_imu.record", "fpv-imu",
            0.0010642251536550791, 9.80665 / 4096.0),
    "left-hand": ("left_imu.record", "gripper-left-imu", 1.0, 1.0),
    "right-hand": ("right_imu.record", "gripper-right-imu", 1.0, 1.0),
}


# ------------------------------------------------------- CyberRT IMU record
def _read_varint(data, i):
    value = shift = 0
    while True:
        byte = data[i]
        i += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, i
        shift += 7


def _parse_fields(data):
    out = []
    i = 0
    while i < len(data):
        try:
            tag, i = _read_varint(data, i)
        except IndexError:
            break
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            value, i = _read_varint(data, i)
        elif wire == 2:
            length, i = _read_varint(data, i)
            value = data[i:i + length]
            i += length
        elif wire == 1:
            value = struct.unpack('<d', data[i:i + 8])[0]
            i += 8
        elif wire == 5:
            value = struct.unpack('<f', data[i:i + 4])[0]
            i += 4
        else:
            break
        out.append((field, wire, value))
    return out


def _imu_payload(content, depth=0):
    """Find the innermost ImuData message (timestamp, acc, gyro) in a message."""
    if depth > 5:
        return None
    fields = {ff: (ww, vv) for ff, ww, vv in _parse_fields(content)}
    if (3 in fields and fields[3][0] in (0, 1) and
            4 in fields and 5 in fields and
            isinstance(fields[4][1], bytes) and isinstance(fields[5][1], bytes)):
        acc_fields = {ff: vv for ff, ww, vv in _parse_fields(fields[4][1])}
        gyro_fields = {ff: vv for ff, ww, vv in _parse_fields(fields[5][1])}
        return (int(fields[3][1]),
                [gyro_fields.get(1), gyro_fields.get(2), gyro_fields.get(3)],
                [acc_fields.get(1), acc_fields.get(2), acc_fields.get(3)])
    for _, (_, value) in fields.items():
        if isinstance(value, bytes):
            found = _imu_payload(value, depth + 1)
            if found is not None:
                return found
    return None


def read_imu_record(path: Path):
    """Parse a CyberRT IMU record -> (timestamps_ns, gyro, acc) sorted by time."""
    if not path.exists():
        raise FileNotFoundError(path)
    full = path.read_bytes()
    header_size = struct.unpack('<Q', full[8:16])[0]
    header = {ff: vv for ff, ww, vv in _parse_fields(full[16:16 + header_size])}
    index_pos = header.get(6)
    if index_pos is None:
        raise SystemExit(f"Unsupported record layout: {path}")
    index = full[index_pos:]
    size = struct.unpack('<Q', index[8:16])[0]
    payload = index[16:16 + size]
    bodies, channel_name, channel_msgs = [], None, 0
    i = 0
    while i < len(payload):
        tag, i = _read_varint(payload, i)
        if tag & 7 != 2:
            break
        length, i = _read_varint(payload, i)
        sub = payload[i:i + length]
        i += length
        fields = {ff: vv for ff, ww, vv in _parse_fields(sub)}
        oneof = next((ff for ff in (101, 102, 103) if ff in fields), None)
        if oneof == 103:
            bodies.append(fields.get(2))
        elif oneof == 101:
            channel = {ff: vv for ff, ww, vv in _parse_fields(fields.get(101))}
            name, count = channel.get(2), channel.get(1) or 0
            if count > channel_msgs:
                channel_msgs = count
                channel_name = name.decode() if isinstance(name, bytes) else name
    stamps, gyros, accs = [], [], []
    for pos in bodies:
        size2 = struct.unpack('<Q', full[pos + 8:pos + 16])[0]
        chunk = full[pos + 16:pos + 16 + size2]
        i2 = 0
        while i2 < len(chunk):
            tag, i2 = _read_varint(chunk, i2)
            if tag & 7 != 2:
                break
            length, i2 = _read_varint(chunk, i2)
            sub = chunk[i2:i2 + length]
            i2 += length
            fields = {ff: vv for ff, ww, vv in _parse_fields(sub)}
            name = fields.get(1)
            if isinstance(name, bytes):
                name = name.decode('utf-8', 'replace')
            content = fields.get(3)
            if isinstance(content, bytes) and name == channel_name:
                found = _imu_payload(content)
                if found is not None:
                    stamps.append(found[0])
                    gyros.append(found[1])
                    accs.append(found[2])
    if not stamps:
        raise SystemExit(f"No IMU samples in {path}")
    order = np.argsort(np.asarray(stamps, dtype=np.int64))
    stamps = np.asarray(stamps, dtype=np.int64)[order]
    gyro = np.asarray(gyros, dtype=float)[order]
    acc = np.asarray(accs, dtype=float)[order]
    keep = np.concatenate([[True], np.diff(stamps) > 0])
    return stamps[keep], gyro[keep], acc[keep]


def frame_transform(frames: dict, name: str, body_name: str) -> np.ndarray:
    """Compose Ext entries along the ParentName chain from a child to body."""
    transform = np.eye(4)
    current = name
    for _ in range(16):
        if current == body_name:
            return transform
        entry = frames[current]
        parent = entry.get("ParentName")
        if not parent or parent not in frames:
            raise SystemExit(f"Frame {name} has no calibration chain to {body_name}")
        transform = extrinsic(entry) @ transform
        current = parent
    raise SystemExit(f"Calibration parent chain cycle at {name}")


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


def load_parquet_timestamps(path: Path):
    """Read frame_timestamps_ns from a worldcode .index.parquet file.

    Worldcode stores the authoritative per-frame timestamps in both
    `<channel>[_960].index.parquet` and the matching JSON index. PyArrow is
    not available in every Python, so fall back to a known interpreter that
    has it; return None when the file is missing or unreadable.
    """
    if not path.exists():
        return None
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(str(path), columns=["frame_timestamps_ns"])
        return [int(v) for v in table.column("frame_timestamps_ns").to_pylist()]
    except Exception:
        pass
    code = ("import json, sys; import pyarrow.parquet as pq; "
            "t = pq.read_table(sys.argv[1], columns=['frame_timestamps_ns']); "
            "print(json.dumps([int(v) for v in "
            "t.column('frame_timestamps_ns').to_pylist()]))")
    for exe in (os.environ.get("WORLDCODE_PARQUET_PYTHON"),
                "/home/tars/miniconda3/envs/wc_imu_check/bin/python",
                "/home/tars/miniconda3/envs/sfm_run/bin/python"):
        if not exe or not Path(exe).exists():
            continue
        try:
            out = subprocess.run([exe, "-c", code, str(path)],
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True,
                                 check=True).stdout
            return json.loads(out.strip().splitlines()[-1])
        except Exception:
            continue
    return None


def attach_index_timestamps(datacore: Path, channel: str, path: Path,
                            frames):
    """Resolve per-frame timestamps from the parquet/json index pair.

    Preferred source is `<video_stem>.index.parquet` (e.g.
    `camera-rtsp-ll-hand_960.index.parquet`), then `<channel>.index.parquet`,
    then the JSON `frame_timestamps_ns` written beside the video.
    """
    json_times = [int(f["frame_timestamps_ns"]) for f in frames]
    parquet_paths = [path.with_suffix(".index.parquet"),
                     datacore / f"{channel}.index.parquet"]
    for pq_path in parquet_paths:
        times = load_parquet_timestamps(pq_path)
        if times is None:
            continue
        if len(times) != len(json_times):
            print(f"[index] {pq_path.name}: {len(times)} rows vs "
                  f"{path.name} {len(json_times)} json rows; ignoring parquet")
            continue
        mismatched = sum(a != b for a, b in zip(times, json_times))
        if mismatched:
            print(f"[index] {pq_path.name}: {mismatched}/{len(times)} "
                  f"timestamps differ from {path.stem}.json; using parquet")
        frames = [dict(f, frame_timestamps_ns=stamp)
                  for f, stamp in zip(frames, times)]
        print(f"[index] {channel}: timestamps from {pq_path.name} "
              f"({len(times)} frames, {mismatched} differs from json)")
        return frames
    print(f"[index] {channel}: using json timestamps ({len(frames)} frames)")
    return frames


def video_variants(datacore: Path, channel: str):
    """List encoded video variants (mp4 + json index) for a channel."""
    variants = []
    for path in sorted(datacore.glob(f"{channel}*.mp4")):
        sidecar = datacore / f"{path.stem}.json"
        if not sidecar.exists():
            continue
        frames = json.loads(sidecar.read_text())
        width = frames[0]["width"] if frames else 0
        height = frames[0]["height"] if frames else 0
        if not width or not height:
            continue
        variants.append({"path": path, "frames": frames,
                         "width": width, "height": height})
    if not variants:
        raise SystemExit(f"No video+index pair found for channel {channel}")
    return variants


def pick_video_pair(datacore: Path, left_channel: str, right_channel: str,
                    want_width: int):
    """Pick left/right video variants with a common native resolution.

    Worldcode normally ships _960/_480/full variants for both cameras, but
    some episodes only have full resolution for one side. Choose a matching
    left/right native size closest to `want_width`; if none exists, use the
    finest available variant on each side and let ffmpeg scale both to the
    requested output size.
    """
    lefts = video_variants(datacore, left_channel)
    rights = video_variants(datacore, right_channel)
    matching = []
    for a in lefts:
        for b in rights:
            if (a["width"], a["height"]) == (b["width"], b["height"]):
                matching.append((abs(a["width"] - want_width), a, b))
    if matching:
        _, left, right = min(matching, key=lambda item: item[0])
    else:
        left = min(lefts, key=lambda v: (v["width"], v["height"]))
        right = min(rights, key=lambda v: (v["width"], v["height"]))
        print(f"[video] no matching native resolution for "
              f"{left_channel}/{right_channel}; using "
              f"{left['width']}x{left['height']} + {right['width']}x{right['height']}"
              f" (scaled to {want_width} wide)")
    left_frames = attach_index_timestamps(
        datacore, left_channel, left["path"], left["frames"])
    right_frames = attach_index_timestamps(
        datacore, right_channel, right["path"], right["frames"])
    return left["path"], left_frames, right["path"], right_frames


def pair_frames_by_timestamp(left_frames, right_frames, max_frames=0,
                             tolerance_s=0.010):
    """Pair left/right frames by capture timestamp, not by stream index.

    Hand camera streams can start with a whole-frame offset (observed: one to
    a few frames for some right-hand pairs, and ~28 frames when the two
    camera clocks differ by ~0.93 s). Comparing the JSON frame timestamps
    finds the true stereo partner for each left frame.
    """
    left_times = [int(f["frame_timestamps_ns"]) for f in left_frames]
    right_times = [int(f["frame_timestamps_ns"]) for f in right_frames]
    tol_ns = int(round(tolerance_s * 1e9))
    pairs = []
    j = 0
    for i, stamp in enumerate(left_times):
        while (j + 1 < len(right_times) and
               abs(right_times[j + 1] - stamp) <= abs(right_times[j] - stamp)):
            j += 1
        if abs(right_times[j] - stamp) <= tol_ns:
            pairs.append((i, j))
            if max_frames > 0 and len(pairs) >= max_frames:
                break
    return pairs


def prepare_hand_masks(args, left_channel: str, right_channel: str,
                       width: int, height: int):
    """Load and resize the per-camera fisheye masks for a hand pair.

    Returns (left_mask, right_mask) as CV_8UC1 0/255 images at the prepared
    resolution, or None when masks are disabled/unavailable.
    """
    if args.pair not in HAND_PAIRS or args.no_mask:
        return None
    mask_dir = args.mask_dir or Path(
        os.environ.get("WORLDCODE_MASK_DIR", str(DEFAULT_MASK_DIR)))
    masks = []
    for channel in (left_channel, right_channel):
        path = mask_dir / f"{channel}.png"
        if not path.exists():
            print(f"[mask] {path} missing; continuing without fisheye mask")
            return None
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"[mask] cannot read {path}; continuing without mask")
            return None
        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height),
                              interpolation=cv2.INTER_NEAREST)
        mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)[1]
        masks.append(mask)
    print(f"[mask] fisheye masks from {mask_dir}: "
          f"{left_channel}={masks[0].mean() / 255:.2f} valid, "
          f"{right_channel}={masks[1].mean() / 255:.2f} valid")
    return masks


def write_mav0(out: Path, stereo: dict, timestamps, gt_tum, rolling_shutter=None):
    """Write a EuRoC-style mav0/ layout so `--euroc-dir` runs show truth.

    cam0 T_BS is identity: the body frame is defined as the left camera, which
    is also the coordinate frame of the exported trajectory and of the mocap
    camera-center truth. Images are symlinked to the prepared folders.
    When rolling_shutter is given it also writes imu0/data.csv + sensor.yaml
    (T_BS = T_body_from_imu) and per-camera row_delay / time_offset metadata.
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
            if rolling_shutter is not None:
                stream.write(
                    f"row_delay: {rolling_shutter['row_delay_s']!r}\n")
                stream.write(
                    f"time_offset: {rolling_shutter['time_offset_s']!r}\n")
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
    if rolling_shutter is not None:
        imu_dir = mav0 / "imu0"
        imu_dir.mkdir(parents=True, exist_ok=True)
        with open(imu_dir / "data.csv", "w") as stream:
            stream.write(
                "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],"
                "w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],"
                "a_RS_S_z [m s^-2]\n")
            for stamp, gyro, acc in rolling_shutter["imu_rows"]:
                stream.write(
                    f"{stamp}," +
                    ",".join(repr(float(v)) for v in (*gyro, *acc)) + "\n")
        with open(imu_dir / "sensor.yaml", "w") as stream:
            stream.write("T_BS:\n  data: [" +
                         ", ".join(repr(float(v)) for v in
                                   np.asarray(rolling_shutter["body_from_imu"],
                                              dtype=float).reshape(-1)) + "]\n")
            stream.write("rate_hz: 200\n")
            stream.write("gyroscope_noise_density: " +
                         repr(float(rolling_shutter["noise"]["gyro"])) + "\n")
            stream.write("accelerometer_noise_density: " +
                         repr(float(rolling_shutter["noise"]["acc"])) + "\n")
            stream.write("gyroscope_random_walk: " +
                         repr(float(rolling_shutter["noise"]["gyro_walk"])) + "\n")
            stream.write("accelerometer_random_walk: " +
                         repr(float(rolling_shutter["noise"]["acc_walk"])) + "\n")
        print(f"[imu] {len(rolling_shutter['imu_rows'])} samples -> "
              f"{imu_dir / 'data.csv'} (row_delay={rolling_shutter['row_delay_s']:.3e}s, "
              f"time_offset={rolling_shutter['time_offset_s'] * 1e3:+.2f}ms)")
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


def build_rolling_shutter(args, worldcode: Path, calibration: dict,
                          cameras: dict, body_name: str, pair: str,
                          scale: float):
    """Parse the pair's IMU record and assemble rolling-shutter metadata."""
    record_name, imu_name, gyro_scale, acc_scale = IMUS[pair]
    record = worldcode / "datacore_record" / record_name
    if not record.exists():
        print(f"[rs] no {record}; skipping rolling-shutter metadata")
        return None
    imus = {entry["name"]: entry["calibration"]
            for entry in calibration.get("sensors", {}).get("imu", [])}
    if imu_name not in imus:
        print(f"[rs] calibration has no IMU {imu_name}; skipping")
        return None
    stamps, gyro, acc = read_imu_record(record)
    gyro = gyro * gyro_scale
    acc = acc * acc_scale
    frames = dict(cameras)
    frames.update(imus)
    body_from_imu = frame_transform(frames, imu_name, body_name)
    noise = imus[imu_name].get("Noise") or {}
    return {
        # row_delay is seconds per image row at the prepared image resolution
        "row_delay_s": (args.rs_row_delay_us * 1e-6) / scale,
        "time_offset_s": args.rs_time_offset_ms * 1e-3,
        "imu_rows": [(int(stamp), g, a)
                     for stamp, g, a in zip(stamps, gyro.tolist(), acc.tolist())],
        "body_from_imu": body_from_imu,
        "imu_name": imu_name,
        "noise": {
            "gyro": noise.get("GyroscopeNoiseDensity", 0.005),
            "acc": noise.get("AccelerometerNoiseDensity", 0.01),
            "gyro_walk": noise.get("GyroscopeRandomWalk", 4.0e-6),
            "acc_walk": noise.get("AccelerometerRandomWalk", 0.0002),
        },
    }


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
    parser.add_argument("--rs-row-delay-fullres-us", "--rs-row-delay-us",
                        dest="rs_row_delay_us", type=float, default=19.02,
                        help="rolling-shutter row delay at full resolution "
                             "(us per sensor row, default 19.02 = physical "
                             "1920x1536 readout 29.2 ms; scaled by --scale for "
                             "the prepared image rows)")
    parser.add_argument("--rs-time-offset-ms", type=float, default=-17.1,
                        help="offset from frame timestamp to optical center / "
                             "center-row exposure time (ms, default -17.1)")
    parser.add_argument(
        "--mask-dir", type=Path,
        help="directory with per-channel fisheye masks (<channel>.png, "
             "e.g. camera-rtsp-ll-hand.png); default config/fisheye_masks/"
             "ISuit-V3. Applied to left-hand/right-hand pairs only.",
    )
    parser.add_argument("--no-mask", action="store_true",
                        help="do not write fisheye masks for hand pairs")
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
    want_height = int(round(left_size[1] * args.scale))
    left_video, left_frames, right_video, right_frames = pick_video_pair(
        datacore, left_channel, right_channel, want_width)
    pairs = pair_frames_by_timestamp(left_frames, right_frames, args.max_frames)
    if len(pairs) < 2:
        raise SystemExit(
            f"Only {len(pairs)} stereo frame pairs matched by timestamp")
    frame_count = len(pairs)
    left_indices = [i for i, _ in pairs]
    timestamp_offset = (pairs[0][1] - pairs[0][0])
    if timestamp_offset != 0 or len(left_indices) != len(left_frames):
        print(f"[sync] paired {frame_count} frames by timestamp "
              f"(left={len(left_frames)}, right={len(right_frames)}, "
              f"initial right-left offset={timestamp_offset} frames)")
    timestamps = [int(left_frames[i]["frame_timestamps_ns"])
                  for i in left_indices]

    native_width = left_frames[0]["width"]
    native_height = left_frames[0]["height"]
    right_native = (right_frames[0]["width"], right_frames[0]["height"])
    width, height = want_width, want_height
    if native_width < want_width or native_height < want_height:
        raise SystemExit(
            f"Wanted {want_width}x{want_height} larger than source "
            f"{native_width}x{native_height}")
    if right_native[0] < want_width or right_native[1] < want_height:
        raise SystemExit(
            f"Wanted {want_width}x{want_height} larger than right source "
            f"{right_native[0]}x{right_native[1]}")
    scale = width / left_size[0]
    resized = ((native_width, native_height) != (width, height) or
               right_native != (width, height))
    print(f"[video] {left_video.name} + {right_video.name}: {frame_count} frames "
          f"{native_width}x{native_height} -> {width}x{height}")

    args.out.mkdir(parents=True, exist_ok=True)
    left_dir, right_dir = args.out / "left", args.out / "right"
    video_filter = (f"scale={width}:{height},format=gray" if resized
                    else "format=gray")
    meta_path = args.out / "frame_pairs.json"
    expected_pairs = [[i, j] for i, j in pairs]
    reuse = False
    if args.keep_frames and meta_path.exists():
        try:
            saved = json.loads(meta_path.read_text())
            replay = saved.get("pairs")
            if (replay == expected_pairs and
                    len(list(left_dir.glob("*.png"))) == frame_count and
                    len(list(right_dir.glob("*.png"))) == frame_count and
                    all((right_dir / name).is_file()
                        for name in (f"{k:06d}.png" for k in range(frame_count)))):
                reuse = True
        except Exception:
            reuse = False
    if reuse:
        print(f"[frames] reuse {frame_count} paired images in {left_dir} / {right_dir}")
    else:
        left_dir.mkdir(exist_ok=True)
        right_dir.mkdir(exist_ok=True)
        for target in (left_dir, right_dir):
            for stale in target.glob("*.png"):
                stale.unlink()
        # Decode each source stream once into a scratch folder, then copy the
        # timestamp-matched frames to the compact output indices. ffmpeg
        # frame order follows the JSON frame list, so scratch index == JSON
        # index.
        scratch_left = args.out / ".left_src"
        scratch_right = args.out / ".right_src"
        for scratch, source in ((scratch_left, left_video),
                                (scratch_right, right_video)):
            if scratch.exists():
                for stale in scratch.glob("*.png"):
                    stale.unlink()
            scratch.mkdir(parents=True, exist_ok=True)
            command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                       "-i", str(source), "-vf", video_filter, "-vsync", "0",
                       "-start_number", "0", str(scratch / "%06d.png")]
            subprocess.run(command, check=True)
            extracted = len(list(scratch.glob("*.png")))
            need = len(left_frames) if scratch == scratch_left else len(right_frames)
            if extracted < need:
                raise SystemExit(
                    f"Decoded {extracted} frames from {source}, expected {need}")
        for k, (i, j) in enumerate(pairs):
            for scratch, idx, target in (
                    (scratch_left, i, left_dir),
                    (scratch_right, j, right_dir)):
                src = scratch / f"{idx:06d}.png"
                dst = target / f"{k:06d}.png"
                if dst.exists():
                    dst.unlink()
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copyfile(src, dst)
        for scratch in (scratch_left, scratch_right):
            shutil.rmtree(scratch, ignore_errors=True)
        meta_path.write_text(json.dumps(
            {"left_channel": left_channel, "right_channel": right_channel,
             "pairs": expected_pairs}, indent=1))
        print(f"[frames] {frame_count} timestamp-paired images -> "
              f"{left_dir} / {right_dir}")

    with open(args.out / "stereo.csv", "w") as stream:
        stream.write("timestamp_ns,filename\n")
        for index, stamp in enumerate(timestamps):
            stream.write(f"{stamp},{index:06d}.png\n")

    hand_masks = prepare_hand_masks(args, left_channel, right_channel,
                                    width, height)
    if hand_masks is not None:
        cv2.imwrite(str(args.out / "mask0.png"), hand_masks[0])
        cv2.imwrite(str(args.out / "mask1.png"), hand_masks[1])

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
    rs = build_rolling_shutter(args, args.worldcode, calibration, cameras,
                               left_channel, args.pair, scale)
    stereo = {
        "version": 1,
        "image_mode": "raw",
        "cam0": camera_entry(left_channel),
        "cam1": camera_entry(right_channel),
        "T_body_from_cam0": body_left.tolist(),
        "T_body_from_cam1": body_right.tolist(),
    }
    if rs is not None:
        stereo["rolling_shutter"] = {
            "row_delay_s": float(rs["row_delay_s"]),
            "time_offset_s": float(rs["time_offset_s"]),
            "imu_csv": "mav0/imu0/data.csv",
            "T_body_from_imu": np.asarray(rs["body_from_imu"]).tolist(),
            "gyro_bias": [0.0, 0.0, 0.0],
        }
    if hand_masks is not None:
        stereo["mask0"] = "mask0.png"
        stereo["mask1"] = "mask1.png"
    with open(args.out / "stereo.yaml", "w") as stream:
        yaml.safe_dump(stereo, stream, sort_keys=False)

    if not args.calib_yaml:
        with open(args.out / "calibration_official.yaml", "w") as stream:
            yaml.safe_dump(calibration, stream, sort_keys=False)

    mav0 = write_mav0(args.out, stereo, timestamps, args.gt_tum, rs)
    mav0_dir = mav0 if mav0 is not None else args.out / "mav0"
    if hand_masks is not None and mav0_dir.is_dir():
        cv2.imwrite(str(mav0_dir / "mask0.png"), hand_masks[0])
        cv2.imwrite(str(mav0_dir / "mask1.png"), hand_masks[1])

    print(f"[calib] baseline {baseline * 1000:.1f} mm, image {width}x{height}")
    print(f"[done] dataset ready: {args.out}")
    print(f"       run: ./build/extras/tiger_vslam --calibration "
          f"{args.out}/stereo.yaml --left-dir {args.out}/left --right-dir "
          f"{args.out}/right --timestamps {args.out}/stereo.csv --image-mode raw "
          f"--anchor-tracking --stereo-cycle --gui --autoplay")
    if mav0 is not None:
        rs_flag = " --rolling-shutter" if rs is not None else ""
        print(f"       gui with truth: ./build/extras/tiger_vslam --euroc-dir "
              f"{mav0} --image-mode raw --anchor-tracking --stereo-cycle"
              f"{rs_flag} --gui --autoplay --output {args.out}/gui_online")
    return 0


if __name__ == "__main__":
    sys.exit(main())
