#!/usr/bin/env python3
"""Convert a TARS worldcode episode into Tiger VSLAM mono/stereo/three-camera inputs.

Worldcode layout (produced by the data platform):

    worldcode_<alias>_<YYYY-MM-DD-HH-MM-SS>_.../
    └── datacore_data/
        ├── <channel>.mp4 / <channel>_960.mp4 / <channel>_480.mp4
        ├── <channel>[_960].json           # per-frame index
        ├── <channel>[_960].index.parquet  # authoritative frame_timestamps_ns
        └── ...
    └── datacore_record/
        ├── fpv_imu.record                 # CyberRT IMU records
        └── left_imu.record / right_imu.record

The script decodes one camera pair (or only the left camera with
--monocular), aligns stereo frames by capture timestamp, and writes a dataset
that Tiger VSLAM can read directly with `--euroc-dir <out>/mav0`:

    <out>/left/*.png, <out>/right/*.png   decoded images
    <out>/stereo.csv                      left-camera timestamps
    <out>/stereo.yaml                     folder-mode raw KB4 stereo calibration
    <out>/mav0/cam0,s cam1, imu0, state_groundtruth_estimate0
                                          EuRoC-style layout for all modes

Tiger VSLAM requires the IMU body frame to be the inertial body (`imu0`
T_BS = identity).  The official worldcode calibration parents the IMU under
the left camera, so this adapter defines the body frame as the pair's IMU and
converts camera extrinsics accordingly.  Mocap truth (`--gt-tum`) is the left
camera-center pose in TUM order (t x y z qx qy qz qw); it is transformed into
the same IMU body frame so the target's evaluator can score both the physical
cam0 trajectory (`trajectory.csv`) and the IMU trajectory
(`trajectory_imu.csv`) without double-applying `cam0` T_BS.

Camera pairs (`--pair`):

    fpv         mipi-fpv-left-camera   / mipi-fpv-right-camera
    left-hand   camera-rtsp-ll-hand    / camera-rtsp-lr-hand
    right-hand  camera-rtsp-rl-hand    / camera-rtsp-rr-hand

Examples:

    # stereo fisheye + VISLAM, FPV pair
    python3 scripts/prepare_worldcode.py \
      --worldcode /path/worldcode_ISuit-V3-01350F61_2026-10-28-15-23-14_0_vlta_reorg_sample_1-0 \
      --out /path/isuit_v3_01350f61_fpv_960 --pair fpv --scale 0.5 \
      --gt-tum /path/camera_center_gt_1028/fpv/2026-10-28-15-23-14/mipi-fpv-left-camera.tum.txt

    # monocular fisheye + VISLAM, left wrist camera only
    python3 scripts/prepare_worldcode.py \
      --worldcode /path/worldcode_ISuit-V3-01350F61_2026-10-28-15-23-14_0_vlta_reorg_sample_1-0 \
      --out /path/isuit_v3_01350f61_lh_mono_960 --pair left-hand --scale 0.5 \
      --monocular --gt-tum /path/camera_center_gt_1028/ll/2026-10-28-15-23-14/camera-rtsp-ll-hand.tum.txt
"""

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import yaml

CALIB_ENDPOINT = "https://open.tars-ai.com/api/v1/device/resource/file/calib"

PAIRS = {
    "fpv": ("mipi-fpv-left-camera", "mipi-fpv-right-camera"),
    "left-hand": ("camera-rtsp-ll-hand", "camera-rtsp-lr-hand"),
    "right-hand": ("camera-rtsp-rl-hand", "camera-rtsp-rr-hand"),
}

# Per-channel fisheye valid-area masks (full-resolution PNG, 255 = usable).
# Wrist cameras see their own gripper/wrist structure and lens vignetting at
# the border; masking those regions keeps features on scene texture.
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MASK_DIR = REPO_ROOT / "config" / "fisheye_masks" / "ISuit-V3"
HAND_PAIRS = {"left-hand", "right-hand"}
UPPER = {"left-hand": "camera-rtsp-lu-hand", "right-hand": "camera-rtsp-ru-hand"}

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
    """Find the innermost ImuData message (timestamp, acc, gyro)."""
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


def root_from_frame(frames: dict, name: str) -> np.ndarray:
    """Compose Ext entries along the ParentName chain up to the root frame."""
    transform = np.eye(4)
    current = name
    for _ in range(16):
        entry = frames[current]
        parent = entry.get("ParentName")
        if not parent or parent == current:
            return transform
        if parent not in frames:
            raise SystemExit(f"Frame {name} has no calibration chain to root")
        transform = extrinsic(entry) @ transform
        current = parent
    raise SystemExit(f"Calibration parent chain cycle at {name}")


def relative_transform(frames: dict, child: str, parent: str) -> np.ndarray:
    """Return T_parent_from_child from the worldcode Ext parent chains."""
    if child == parent:
        return np.eye(4)
    return np.linalg.inv(root_from_frame(frames, parent)) @ root_from_frame(
        frames, child)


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


def matrix_to_quaternion_wxyz(rotation):
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    trace = float(np.trace(rotation))
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        w = 0.25 * s
        x = (rotation[2, 1] - rotation[1, 2]) / s
        y = (rotation[0, 2] - rotation[2, 0]) / s
        z = (rotation[1, 0] - rotation[0, 1]) / s
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2
        w = (rotation[2, 1] - rotation[1, 2]) / s
        x = 0.25 * s
        y = (rotation[0, 1] + rotation[1, 0]) / s
        z = (rotation[0, 2] + rotation[2, 0]) / s
    elif rotation[1, 1] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2
        w = (rotation[0, 2] - rotation[2, 0]) / s
        x = (rotation[0, 1] + rotation[1, 0]) / s
        y = 0.25 * s
        z = (rotation[1, 2] + rotation[2, 1]) / s
    else:
        s = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2
        w = (rotation[1, 0] - rotation[0, 1]) / s
        x = (rotation[0, 2] + rotation[2, 0]) / s
        y = (rotation[1, 2] + rotation[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def extrinsic(calibration: dict) -> np.ndarray:
    """Build T_parent_from_child from a worldcode Ext block (quaternion-wxyz)."""
    transform = np.eye(4)
    ext = calibration.get("Ext") or {}
    transform[:3, :3] = quaternion_wxyz_to_matrix(ext["Rotation"])
    transform[:3, 3] = ext["Translation"]
    return transform


def load_parquet_timestamps(path: Path):
    """Read frame_timestamps_ns from a worldcode .index.parquet file."""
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
                str(Path.home() / "miniconda3/envs/wc_imu_check/bin/python"),
                str(Path.home() / "miniconda3/envs/sfm_run/bin/python")):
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


def attach_index_timestamps(datacore: Path, channel: str, path: Path, frames):
    """Resolve per-frame timestamps from the parquet/json index pair."""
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


def pick_video(datacore: Path, channel: str, want_width: int):
    """Pick the video variant closest to the requested output width."""
    variants = video_variants(datacore, channel)
    variant = min(variants, key=lambda v: abs(v["width"] - want_width))
    variant["frames"] = attach_index_timestamps(
        datacore, channel, variant["path"], variant["frames"])
    return variant


def pick_video_pair(datacore: Path, left_channel: str, right_channel: str,
                    want_width: int):
    """Pick left/right video variants with a common native resolution."""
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
    left["frames"] = attach_index_timestamps(
        datacore, left_channel, left["path"], left["frames"])
    right["frames"] = attach_index_timestamps(
        datacore, right_channel, right["path"], right["frames"])
    return left["path"], left["frames"], right["path"], right["frames"]


def pair_frames_by_timestamp(left_frames, right_frames, max_frames=0,
                             tolerance_s=0.010):
    """Pair left/right frames by capture timestamp, not by stream index."""
    left_times = [int(f["frame_timestamps_ns"]) for f in left_frames]
    right_times = [int(f["frame_timestamps_ns"]) for f in right_frames]
    tol_ns = int(round(tolerance_s * 1e9))
    if any(a >= b for stamps in (left_times, right_times)
           for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Camera timestamps must be strictly increasing")
    pairs = []
    j = 0
    for i, stamp in enumerate(left_times):
        if j == len(right_times):
            break
        while (j + 1 < len(right_times) and
               abs(right_times[j + 1] - stamp) <= abs(right_times[j] - stamp)):
            j += 1
        if abs(right_times[j] - stamp) <= tol_ns:
            pairs.append((i, j))
            j += 1
            if max_frames > 0 and len(pairs) >= max_frames:
                break
    return pairs


def prepare_masks(args, channels, width: int, height: int):
    """Load and resize per-camera fisheye masks for hand pairs."""
    if args.pair not in HAND_PAIRS or args.no_mask:
        return None
    mask_dir = args.mask_dir or Path(
        os.environ.get("WORLDCODE_MASK_DIR", str(DEFAULT_MASK_DIR)))
    masks = []
    for channel in channels:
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
    print(f"[mask] fisheye masks from {mask_dir}: " + ", ".join(
        f"{channel}={mask.mean() / 255:.2f} valid"
        for channel, mask in zip(channels, masks)))
    return masks


def decode_video(source: Path, scratch: Path, filter_text: str, expected: int,
                 temporary_frames: bool = False):
    scratch.mkdir(parents=True)
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if temporary_frames:
        command += ["-threads", "2", "-filter_threads", "1"]
    command += ["-i", str(source), "-vf", filter_text, "-vsync", "0"]
    if temporary_frames:
        command += ["-threads", "2", "-compression_level", "0"]
    command += ["-start_number", "0", str(scratch / "%06d.png")]
    subprocess.run(command, check=True)
    extracted = len(list(scratch.glob("*.png")))
    if extracted < expected:
        raise SystemExit(
            f"Decoded {extracted} frames from {source}, expected {expected}")


def link_or_copy(source: Path, target: Path):
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def rolling_shutter_metadata(row_delay_us, time_offset_ms, scale_y):
    """Convert full-resolution row timing to seconds per prepared image row."""
    if not (np.isfinite(row_delay_us) and row_delay_us > 0 and scale_y > 0
            and np.isfinite(time_offset_ms) and abs(time_offset_ms) <= 1000):
        raise ValueError("invalid rolling shutter timing or image scale")
    return {
        "row_delay_s": float(row_delay_us * 1e-6 / scale_y),
        "time_offset_s": float(time_offset_ms * 1e-3),
        "imu_csv": "mav0/imu0/data.csv",
        "T_body_from_imu": np.eye(4).tolist(),
    }


def write_camera_sensor(directory: Path, calibration, timing=None):
    directory.mkdir(parents=True, exist_ok=True)
    def inline(values):
        return "[" + ", ".join(repr(float(v)) for v in values) + "]"
    with open(directory / "sensor.yaml", "w") as stream:
        stream.write("camera_model: pinhole\n")
        stream.write("distortion_model: equidistant\n")
        stream.write(f"intrinsics: {inline(calibration['intrinsics'])}\n")
        stream.write(
            f"distortion_coefficients: {inline(calibration['distortion'])}\n")
        stream.write(f"resolution: {inline(calibration['resolution'])}\n")
        if timing is not None:
            stream.write(f"row_delay: {timing['row_delay_s']!r}\n")
            stream.write(f"time_offset: {timing['time_offset_s']!r}\n")
        stream.write(
            f"T_BS:\n  data: {inline(np.asarray(calibration['T_body_from_cam'], dtype=float).reshape(-1))}\n")


def body_pose_from_camera_center(position, rotation, camera_from_body):
    """Map a left-camera-center truth pose to the IMU body frame.

    T_RB = T_RC * T_CB, where camera_from_body = T_CB = inv(T_BC).
    """
    position = np.asarray(position, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    return (position + rotation @ np.asarray(camera_from_body)[:3, 3],
            rotation @ np.asarray(camera_from_body)[:3, :3])


def write_mav0(out: Path, stereo: dict, timestamps, gt_tum, args,
               body_from_cam0: np.ndarray, rolling_metadata=None, right_timestamps=None):
    """Write a EuRoC-style mav0/ layout readable by Tiger VSLAM.

    cam0/cam1 T_BS are body_from_camera with body = IMU frame (or the left
    camera if the calibration has no IMU chain).  imu0 T_BS is identity.
    Ground truth is converted from the left camera centre to the same body
    frame.  Images are symlinked to the prepared folders.
    """
    mav0 = out / "mav0"
    for side in range(1 if args.monocular else 2):
        link = mav0 / f"cam{side}/data"
        if link.exists() and not link.is_symlink():
            raise ValueError(f"Refusing to replace existing image data in {link}")
        if not stereo.get(f"mask{side}") and (mav0 / f"mask{side}.png").exists():
            raise ValueError("Existing camera mask would be reused. Choose a new output directory.")
    if not args.monocular:
        right_timestamps = timestamps if right_timestamps is None else right_timestamps
        if (len(right_timestamps) != len(timestamps) or
                any(a >= b for a, b in zip(right_timestamps, right_timestamps[1:])) or
                any(abs(a - b) > 10_000_000 for a, b in zip(timestamps, right_timestamps))):
            raise ValueError("Invalid right camera capture timestamps")
        # data.csv uses common pair keys for EuRoC consumers. Keep true
        # exposure times separately so the RS warp targets cam0 for both eyes.
        (mav0 / "cam1").mkdir(parents=True, exist_ok=True)
        with (mav0 / "cam1/capture.csv").open("w") as stream:
            stream.write("#pair_timestamp_ns,capture_timestamp_ns\n")
            for stamp, capture in zip(timestamps, right_timestamps):
                stream.write(f"{stamp},{capture}\n")
    sides = [("cam0", "cam0", "left")]
    if not args.monocular:
        sides.append(("cam1", "cam1", "right"))
    for side, key, folder in sides:
        directory = mav0 / side
        directory.mkdir(parents=True, exist_ok=True)
        camera = dict(stereo[key])
        camera["T_body_from_cam"] = (body_from_cam0 if side == "cam0"
                                     else np.asarray(stereo["T_body_from_cam1"],
                                                     dtype=float))
        write_camera_sensor(directory, camera, stereo.get("rolling_shutter"))
        with open(directory / "data.csv", "w") as stream:
            stream.write("#timestamp [ns],filename\n")
            for index, stamp in enumerate(timestamps):
                stream.write(f"{stamp},{index:06d}.png\n")
        link = directory / "data"
        # A prepared clip may move from scratch storage to the replay cache.
        target = os.path.relpath(out / folder, directory)
        if not link.is_symlink() or os.readlink(link) != target:
            if link.is_symlink():
                link.unlink()
            link.symlink_to(target)

    if rolling_metadata is not None:
        imu_dir = mav0 / "imu0"
        imu_dir.mkdir(parents=True, exist_ok=True)
        with open(imu_dir / "data.csv", "w") as stream:
            stream.write(
                "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],"
                "w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],"
                "a_RS_S_z [m s^-2]\n")
            for stamp, gyro, acc in rolling_metadata["imu_rows"]:
                stream.write(
                    f"{stamp}," +
                    ",".join(repr(float(v)) for v in (*gyro, *acc)) + "\n")
        with open(imu_dir / "sensor.yaml", "w") as stream:
            stream.write(
                "T_BS:\n  data: [" +
                ", ".join(repr(float(v)) for v in
                          np.asarray(rolling_metadata["body_from_imu"],
                                     dtype=float).reshape(-1)) + "]\n")
            stream.write("rate_hz: 200\n")
            stream.write("gyroscope_noise_density: " +
                         repr(float(rolling_metadata["noise"]["gyro"])) + "\n")
            stream.write("accelerometer_noise_density: " +
                         repr(float(rolling_metadata["noise"]["acc"])) + "\n")
            stream.write("gyroscope_random_walk: " +
                         repr(float(rolling_metadata["noise"]["gyro_walk"])) + "\n")
            stream.write("accelerometer_random_walk: " +
                         repr(float(rolling_metadata["noise"]["acc_walk"])) + "\n")
        print(f"[imu] {len(rolling_metadata['imu_rows'])} samples -> "
              f"{imu_dir / 'data.csv'}")

    if args.monocular and stereo.get("mask0"):
        mask_src = out / stereo["mask0"]
        if mask_src.exists():
            cv2.imwrite(str(mav0 / "mask0.png"),
                        cv2.imread(str(mask_src), cv2.IMREAD_GRAYSCALE))
    elif stereo.get("mask0") and stereo.get("mask1"):
        for name in ("mask0.png", "mask1.png"):
            cv2.imwrite(str(mav0 / name),
                        cv2.imread(str(out / name), cv2.IMREAD_GRAYSCALE))

    if gt_tum is not None:
        truth_dir = mav0 / "state_groundtruth_estimate0"
        truth_dir.mkdir(parents=True, exist_ok=True)
        camera_from_body = np.linalg.inv(body_from_cam0)
        rows = []
        for line in Path(gt_tum).read_text().splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            values = [float(v) for v in line.split()]
            if len(values) != 8:
                raise SystemExit(f"Invalid ground-truth TUM row: {line}")
            stamp_ns = int(round(values[0] * 1e9))
            position = np.asarray(values[1:4], dtype=float)
            qx, qy, qz, qw = values[4:8]
            rotation = quaternion_wxyz_to_matrix([qw, qx, qy, qz])
            if args.gt_frame == "camera":
                # T_RB = T_RC * T_CB: the source truth is the left camera
                # center; target stores body (IMU) truth with cam0 T_BS.
                position, rotation = body_pose_from_camera_center(
                    position, rotation, camera_from_body)
            qw, qx, qy, qz = matrix_to_quaternion_wxyz(rotation)
            rows.append((stamp_ns, position.tolist() + [qw, qx, qy, qz]))
        if len(rows) < 2:
            raise SystemExit(f"Ground truth has fewer than two poses: {gt_tum}")
        with open(truth_dir / "data.csv", "w") as stream:
            stream.write(
                "#timestamp [ns],p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],"
                "q_RS_w [],q_RS_x [],q_RS_y [],q_RS_z []\n")
            for stamp_ns, pose in rows:
                stream.write(
                    f"{stamp_ns}," +
                    ",".join(repr(float(v)) for v in pose) + "\n")
        with open(truth_dir / "sensor.yaml", "w") as stream:
            stream.write("# worldcode mocap truth in IMU body frame\n")
            stream.write("T_BS:\n  data: [1, 0, 0, 0, 0, 1, 0, 0, "
                         "0, 0, 1, 0, 0, 0, 0, 1]\n")
        print(f"[truth] {len(rows)} poses -> {truth_dir / 'data.csv'} "
              f"({args.gt_frame} -> body)")
    return mav0


def read_imu_correction(path: Path, worldcode: Path, calibration: dict, imu_name: str):
    """Read an explicit, device-specific calibration in the raw IMU frame."""
    profile = yaml.safe_load(path.read_text())
    if not isinstance(profile, dict) or set(profile) != {"device", "sensors"}:
        raise ValueError("IMU correction requires device and sensors")
    alias = profile["device"]
    sn, _ = parse_worldcode_name(worldcode)
    if (not isinstance(alias, str) or calibration.get("alias") != alias or
            alias != worldcode.name.split("_")[1] or alias.split("-")[-1].upper() != sn):
        raise ValueError("IMU correction does not match recording and calibration device")
    sensors = profile["sensors"]
    known = {imu[1] for imu in IMUS.values()}
    if not isinstance(sensors, dict) or sensors.keys() - known or imu_name not in sensors:
        raise ValueError(f"Invalid IMU correction sensor list for {imu_name}")
    # An explicit empty entry keeps an unmodified sensor in a two-hand batch.
    params = sensors[imu_name]
    if not isinstance(params, dict) or params.keys() - {"gyro_matrix", "accel_bias"}:
        raise ValueError(f"Invalid IMU correction parameters for {imu_name}")
    matrix = np.asarray(params.get("gyro_matrix", np.eye(3)), dtype=float)
    bias = np.asarray(params.get("accel_bias", np.zeros(3)), dtype=float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or
            np.linalg.norm(matrix - np.eye(3), ord=2) >= 1):
        raise ValueError("Expected a finite, near-identity 3x3 gyro_matrix")
    if bias.shape != (3,) or not np.isfinite(bias).all():
        raise ValueError("Expected a finite 3-vector accel_bias in m/s^2")
    return matrix, bias


def build_imu(args, worldcode: Path, calibration: dict, cameras: dict,
              body_name: str, pair: str):
    """Parse the pair's IMU record and assemble imu0 metadata."""
    record_name, imu_name, gyro_scale, acc_scale = IMUS[pair]
    record = worldcode / "datacore_record" / record_name
    if not record.exists():
        print(f"[imu] no {record}; skipping IMU metadata")
        return None
    imus = {entry["name"]: entry["calibration"]
            for entry in calibration.get("sensors", {}).get("imu", [])}
    if imu_name not in imus:
        print(f"[imu] calibration has no IMU {imu_name}; skipping")
        return None
    stamps, gyro, acc = read_imu_record(record)
    gyro = gyro * gyro_scale
    acc = acc * acc_scale
    if args.imu_correction:
        matrix, bias = read_imu_correction(args.imu_correction, worldcode, calibration, imu_name)
        gyro = gyro @ matrix.T
        acc = acc - bias
        print(f"[imu] applied {args.imu_correction} to {imu_name} in sensor frame")
    frames = dict(cameras)
    frames.update(imus)
    body_from_imu = relative_transform(frames, imu_name, body_name)
    noise = imus[imu_name].get("Noise") or {}
    return {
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


def upper_pairs(timestamps, frames):
    """(primary slot, upper frame) without trimming the primary stereo stream."""
    ref = [{"frame_timestamps_ns": stamp} for stamp in timestamps]
    return pair_frames_by_timestamp(ref, frames)


def write_upper(args, channel, video, matches, timestamps, camera, timing):
    """Write a sparse, independent raw sensor, indexed by reference timestamps."""
    root = args.out / "mav0"
    dest = root / "cam2"
    width, height = camera["resolution"]
    source = video["path"]
    pairs = [[slot, index, timestamps[slot],
              int(video["frames"][index]["frame_timestamps_ns"])]
             for slot, index in matches]
    metadata = dict(channel=channel, source=source.name, size=source.stat().st_size,
                    mtime=source.stat().st_mtime_ns, resolution=[width, height], pairs=pairs)
    manifest = dest / "frame_pairs.json"
    if (dest.is_symlink() or (dest / "data").is_symlink() or
            (dest.exists() and not manifest.is_file())):
        raise ValueError(f"Choose a new output directory to protect {dest}")
    mask = None
    if not args.no_mask:
        directory = args.mask_dir or Path(os.environ.get("WORLDCODE_MASK_DIR", DEFAULT_MASK_DIR))
        if (directory / f"{channel}.png").is_file():
            loaded = prepare_masks(args, [channel], width, height)
            if loaded is None:
                raise ValueError(f"Invalid upper camera mask for {channel}")
            mask = loaded[0]
    if mask is None and (root / "mask2.png").exists():
        raise ValueError("Existing upper mask would be reused. Choose a new output directory.")
    reuse = (args.keep_frames and manifest.is_file() and
             json.loads(manifest.read_text()) == metadata and
             all((dest / f"data/{k:06d}.png").is_file() for k, _ in matches))
    if not reuse:
        with tempfile.TemporaryDirectory(dir=args.out, prefix=".upper-") as scratch:
            frames = Path(scratch) / "frames"
            native = (video["width"], video["height"])
            vf = "format=gray" if native == (width, height) else f"scale={width}:{height},format=gray"
            decode_video(source, frames, vf, len(video["frames"]), args.temporary_frames)
            (dest / "data").mkdir(parents=True, exist_ok=True)
            for slot, index in matches:
                link_or_copy(frames / f"{index:06d}.png", dest / f"data/{slot:06d}.png")
        manifest.write_text(json.dumps(metadata, indent=1))
    if mask is not None and not cv2.imwrite(str(root / "mask2.png"), mask):
        raise ValueError("Cannot write upper mask")
    write_camera_sensor(dest, camera, timing)
    with (dest / "data.csv").open("w") as images, (dest / "capture.csv").open("w") as captures:
        images.write("#timestamp [ns],filename\n")
        captures.write("#pair_timestamp_ns,capture_timestamp_ns\n")
        for slot, _, stamp, capture in pairs:
            images.write(f"{stamp},{slot:06d}.png\n")
            captures.write(f"{stamp},{capture}\n")
    print(f"[cam2] {channel}: {len(pairs)}/{len(timestamps)} synchronized frames, "
          f"mask={'file' if mask is not None else 'none'}")


def main():
    # Library callers can load this file by path, without putting scripts/ on sys.path.
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worldcode", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pair", choices=sorted(PAIRS), default="fpv")
    parser.add_argument("--trinocular", action="store_true",
                        help="also prepare the wrist's upper camera as mav0/cam2")
    parser.add_argument(
        "--monocular", action="store_true",
        help="decode only the left camera; mav0 then contains cam0 only and "
             "is selected with tiger_vslam --monocular",
    )
    parser.add_argument(
        "--paired-timestamps", action="store_true",
        help="with --monocular, keep the same cam0 exposures as a stereo replay",
    )
    parser.add_argument(
        "--scale", type=float, default=0.5,
        help="image scale relative to the calibrated resolution (default 0.5)",
    )
    parser.add_argument("--rs-row-delay-fullres-us", type=float, default=19.02,
                        help="sensor row delay at full resolution in microseconds")
    parser.add_argument("--rs-time-offset-ms", type=float,
                        help="frame timestamp to principal row exposure in ms (RS only, default -17.1 or validated rig)")
    parser.add_argument("--sn", help="override device serial number")
    parser.add_argument("--date", help="override query date (yyyyMMdd)")
    parser.add_argument(
        "--calib-yaml", type=Path,
        help="use an already downloaded calibration YAML instead of the API",
    )
    rig_source = parser.add_mutually_exclusive_group()
    rig_source.add_argument("--rig-state", type=Path,
                            help="apply a validated three-camera and IMU calibration from past recordings")
    rig_source.add_argument("--online-rig-state", type=Path,
                            help="apply the current rig at startup and continuously calibrate for the next map")
    parser.add_argument("--sentinel-root", type=Path, help="calib_sentinel checkout for --online-rig-state")
    import rig_options
    rig_options.add_options(parser)
    rig_source.add_argument("--sentinel-state", type=Path,
                        help="opt in to a validated consensus from earlier stereo recordings")
    parser.add_argument("--imu-correction", type=Path,
                        help="optional device-specific gyro_matrix and accel_bias YAML")
    parser.add_argument("--internal-token", default=os.environ.get("WORLDCODE_CALIB_TOKEN"),
                        help="calibration API credential (default: WORLDCODE_CALIB_TOKEN)")
    parser.add_argument(
        "--gt-tum", type=Path,
        help="mocap ground-truth TUM file (t x y z qx qy qz qw) for the "
             "pair's left camera center; converted to IMU body frame",
    )
    parser.add_argument(
        "--gt-frame", choices=("camera", "body"), default="camera",
        help="frame of --gt-tum poses (default: camera = left camera center)",
    )
    parser.add_argument("--max-frames", type=int, default=0,
                        help="keep only the first N frames/pairs (0 = all)")
    parser.add_argument("--temporary-frames", action="store_true",
                        help="use uncompressed PNGs and limit ffmpeg threads for scratch runs")
    parser.add_argument("--keep-frames", action="store_true",
                        help="reuse frames already present in the output folders")
    parser.add_argument(
        "--mask-dir", type=Path,
        help="directory with per-channel fisheye masks (<channel>.png); "
             "default config/fisheye_masks/ISuit-V3 (hand pairs only)",
    )
    parser.add_argument("--no-mask", action="store_true",
                        help="do not write fisheye masks for hand pairs")
    args = parser.parse_args()
    if (args.rig_state or args.online_rig_state) and not args.trinocular:
        parser.error("Rig calibration requires --trinocular")
    if args.online_rig_state:
        if not args.sentinel_root or args.rs_time_offset_ms is None:
            parser.error("--online-rig-state requires --sentinel-root and --rs-time-offset-ms")
        if args.imu_correction:
            parser.error("Online calibration expects the same raw IMU as the VIO input")
    elif rig_options.requested(args) or args.sentinel_root:
        parser.error("Online options require --online-rig-state")
    if args.trinocular and (args.monocular or args.pair not in UPPER):
        parser.error("--trinocular requires a left-hand or right-hand stereo pair")

    datacore = args.worldcode / "datacore_data"
    if not datacore.is_dir():
        raise SystemExit(f"Missing {datacore}")
    left_channel, right_channel = PAIRS[args.pair]

    if args.calib_yaml:
        calibration = yaml.safe_load(args.calib_yaml.read_text())
    else:
        if not args.internal_token:
            parser.error("supply --calib-yaml for offline use or set WORLDCODE_CALIB_TOKEN")
        sn = args.sn or parse_worldcode_name(args.worldcode)[0]
        date = args.date or parse_worldcode_name(args.worldcode)[1]
        calibration = fetch_calibration_yaml(sn, date, args.internal_token)

    cameras = {
        entry["name"]: entry["calibration"]
        for entry in calibration["sensors"]["camera"]
    }
    channels = [left_channel] if args.monocular else [left_channel, right_channel]
    upper = UPPER[args.pair] if args.trinocular else None
    for channel in channels + ([upper] if upper else []):
        if channel not in cameras:
            raise SystemExit(f"Calibration has no camera {channel}")

    left_size = cameras[left_channel]["ImageSize"]
    want_width = int(round(left_size[0] * args.scale))
    want_height = int(round(left_size[1] * args.scale))
    if args.monocular and not args.paired_timestamps:
        selected = pick_video(datacore, left_channel, want_width)
        left_video, left_frames = selected["path"], selected["frames"]
        right_video = right_frames = None
        indices = list(range(len(left_frames)))
        if args.max_frames > 0:
            indices = indices[:args.max_frames]
        right_indices = None
        native_width = left_frames[0]["width"]
        native_height = left_frames[0]["height"]
        resized = (native_width, native_height) != (want_width, want_height)
        width, height = want_width, want_height
        scale = width / left_size[0]
        print(f"[video] {left_video.name}: {len(indices)} frames "
              f"{native_width}x{native_height} -> {width}x{height}")
    else:
        left_video, left_frames, right_video, right_frames = pick_video_pair(
            datacore, left_channel, right_channel, want_width)
        pairs = pair_frames_by_timestamp(left_frames, right_frames, args.max_frames)
        if len(pairs) < 2:
            raise SystemExit(
                f"Only {len(pairs)} stereo frame pairs matched by timestamp")
        indices = [i for i, _ in pairs]
        right_indices = [j for _, j in pairs]
        timestamp_offset = pairs[0][1] - pairs[0][0]
        if timestamp_offset != 0 or len(indices) != len(left_frames):
            print(f"[sync] paired {len(pairs)} frames by timestamp "
                  f"(left={len(left_frames)}, right={len(right_frames)}, "
                  f"initial right-left offset={timestamp_offset} frames)")
        native_width = left_frames[0]["width"]
        native_height = left_frames[0]["height"]
        right_native = (right_frames[0]["width"], right_frames[0]["height"])
        for side, native in (("left", (native_width, native_height)),
                             ("right", right_native)):
            if native[0] < want_width or native[1] < want_height:
                raise SystemExit(
                    f"Wanted {want_width}x{want_height} larger than {side} "
                    f"source {native[0]}x{native[1]}")
        width, height = want_width, want_height
        scale = width / left_size[0]
        resized = ((native_width, native_height) != (width, height) or
                   right_native != (width, height))
        print(f"[video] {left_video.name} + {right_video.name}: {len(indices)} "
              f"frames {native_width}x{native_height} -> {width}x{height}")

    timestamps = [int(left_frames[i]["frame_timestamps_ns"]) for i in indices]

    sentinel_report = rig_report = None
    original_calibration = calibration
    engine = None
    if args.rig_state or args.online_rig_state:
        import rig_calibration
        if args.online_rig_state:
            import online_rig
            identity = rig_calibration.reference(calibration, args.pair)
            try:
                config = rig_options.resolve(args, args.online_rig_state)
            except ValueError as exc:
                parser.error(str(exc))
            engine = online_rig.open_stream(identity, args.rs_time_offset_ms,
                                            args.rs_row_delay_fullres_us, args.sentinel_root,
                                            args.online_rig_state, config)
            rig = engine.state
        else:
            rig = rig_calibration.read(args.rig_state)
        working = rig_calibration.for_session(rig, calibration, args.pair, args.worldcode.name,
                                              timestamps[0], args.rs_row_delay_fullres_us)
        online = rig["schema"] in ("tiger-online-rig-v1", "tiger-online-rig-v2")
        if working is not None or online:
            if args.rs_time_offset_ms is not None and not np.isclose(
                    args.rs_time_offset_ms, rig["offset_ms"], rtol=0., atol=1.e-9):
                parser.error("--rs-time-offset-ms differs from the full-rig calibration")
            args.rs_time_offset_ms = rig["offset_ms"]
        action = "KEEP_OFFLINE"
        if working is not None:
            calibration = working
            cameras = {c["name"]: c["calibration"] for c in working["sensors"]["camera"]}
            action = "ONLINE_RIG" if online else "FULL_RIG"
        rig_report = dict(action=action, state=rig)
        print(f"[rig] {action} {args.pair}")
    if args.rs_time_offset_ms is None:
        args.rs_time_offset_ms = -17.1
    if args.sentinel_state:
        if args.monocular:
            parser.error("--sentinel-state requires a stereo reference pair")
        import sentinel_consensus
        state = sentinel_consensus.read(args.sentinel_state)
        q = sentinel_consensus.for_session(state, calibration, (left_channel, right_channel),
                                            args.worldcode.name, timestamps[0])
        if q is not None:
            # Replace the absolute right-to-left orientation only in the working chain.
            # The original YAML, lever arm, cam0, upper camera and mocap stay fixed.
            right = cameras[right_channel]
            cameras[right_channel] = dict(right, Ext=dict(right["Ext"], Rotation=q))
        action = "ROTATION_ONLY" if q is not None else "KEEP_OFFLINE"
        sentinel_report = dict(action=action, state=state)
        print(f"[sentinel] {action} {right_channel} -> {left_channel}")

    if upper:
        if (cameras[upper].get("ParentName") != left_channel or
                cameras[upper]["ImageSize"] != left_size):
            raise ValueError("Upper camera must be calibrated relative to its own wrist cam0")
        upper_video = pick_video(datacore, upper, width)
        if upper_video["width"] < width or upper_video["height"] < height:
            raise ValueError("Upper camera video smaller than requested resolution")
        matches = upper_pairs(timestamps, upper_video["frames"])
        if len(matches) < 3:
            raise ValueError("Need at least three synchronized upper frames")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sentinel_applied.json").unlink(missing_ok=True)
    (args.out / "rig_applied.json").unlink(missing_ok=True)
    frame_count = len(indices)
    left_dir = args.out / "left"
    right_dir = args.out / "right"
    video_filter = (f"scale={width}:{height},format=gray" if resized
                    else "format=gray")
    meta_path = args.out / "frame_pairs.json"
    expected_pairs = [[i, j] for i, j in
                      zip(indices, right_indices or indices)]
    videos = [left_video] if args.monocular else [left_video, right_video]
    sources = [(v.name, v.stat().st_size, v.stat().st_mtime_ns) for v in videos]
    identity = dict(sources=[list(x) for x in sources], width=width, height=height)
    reuse = False
    if args.keep_frames and meta_path.exists():
        try:
            saved = json.loads(meta_path.read_text())
            replay = saved.get("pairs") if saved.get("input") == identity else None
            left_ok = all((left_dir / f"{k:06d}.png").is_file() for k in range(frame_count))
            if args.monocular:
                reuse = left_ok and saved.get("monocular", False) and replay == expected_pairs
            else:
                reuse = (replay == expected_pairs and left_ok and
                         all((right_dir / f"{k:06d}.png").is_file()
                             for k in range(frame_count)))
        except Exception:
            reuse = False
    if reuse:
        print(f"[frames] reuse {frame_count} images in {left_dir}"
              + ("" if args.monocular else f" / {right_dir}"))
    else:
        # Decode both streams into private directories before changing the
        # prepared images. Never clean a user's camera source or its symlinks.
        jobs = [(left_video, left_dir, left_frames, indices)]
        if not args.monocular:
            jobs.append((right_video, right_dir, right_frames, right_indices))
        for _, dest, _, _ in jobs:
            if (dest.is_symlink() or
                    (not meta_path.is_file() and any(dest.glob("*.png")))):
                raise ValueError(f"Choose a new output directory to protect images in {dest}")
        with tempfile.TemporaryDirectory(dir=args.out, prefix=".decode-") as scratch:
            for video, dest, frames, _ in jobs:
                decode_video(video, Path(scratch) / dest.name, video_filter, len(frames),
                             args.temporary_frames)
            for _, dest, _, selected in jobs:
                dest.mkdir(exist_ok=True)
                for k, i in enumerate(selected):
                    link_or_copy(Path(scratch) / dest.name / f"{i:06d}.png",
                                 dest / f"{k:06d}.png")
        meta_path.write_text(json.dumps(
            {"input": identity, "left_channel": left_channel,
             "right_channel": None if args.monocular else right_channel,
             "monocular": args.monocular,
             "pairs": expected_pairs}, indent=1))
        print(f"[frames] {frame_count} images -> {left_dir}"
              + ("" if args.monocular else f" / {right_dir}"))

    with open(args.out / "stereo.csv", "w") as stream:
        stream.write("timestamp_ns,filename\n")
        for index, stamp in enumerate(timestamps):
            stream.write(f"{stamp},{index:06d}.png\n")

    masks = prepare_masks(args, channels, width, height)

    # The target's inertial body is the IMU frame (imu0 T_BS = identity).
    imu_name = IMUS[args.pair][1]
    imus = {entry["name"]: entry["calibration"]
            for entry in calibration.get("sensors", {}).get("imu", [])}
    frames = dict(cameras)
    frames.update(imus)
    body_name = left_channel
    if imu_name in frames:
        try:
            root_from_frame(frames, imu_name)
            body_name = imu_name
        except SystemExit:
            print(f"[calib] no chain {imu_name} -> root; "
                  f"using {left_channel} as body")
    body_from_cam0 = relative_transform(frames, left_channel, body_name)
    if body_name != imu_name:
        print("[calib] WARNING: body is not the IMU frame; IMU disabled")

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

    stereo = {"version": 1, "image_mode": "raw"}
    stereo["cam0"] = camera_entry(left_channel)
    stereo["T_body_from_cam0"] = body_from_cam0.tolist()
    if not args.monocular:
        body_from_cam1 = relative_transform(frames, right_channel, body_name)
        stereo["cam1"] = camera_entry(right_channel)
        stereo["T_body_from_cam1"] = body_from_cam1.tolist()
        baseline = np.linalg.norm(body_from_cam1[:3, 3] - body_from_cam0[:3, 3])
    else:
        baseline = 0.0
    if masks is not None:
        if args.monocular:
            cv2.imwrite(str(args.out / "mask0.png"), masks[0])
            stereo["mask0"] = "mask0.png"
        else:
            cv2.imwrite(str(args.out / "mask0.png"), masks[0])
            cv2.imwrite(str(args.out / "mask1.png"), masks[1])
            stereo["mask0"] = "mask0.png"
            stereo["mask1"] = "mask1.png"

    rolling = build_imu(args, args.worldcode, calibration, cameras, body_name,
                        args.pair) if body_name == imu_name else None
    if upper and rolling is None:
        raise ValueError("Trinocular WorldCode VI requires the matching wrist IMU and extrinsics")
    if args.imu_correction and rolling is None:
        raise SystemExit(f"Cannot apply IMU correction without a calibrated {imu_name} record")
    if rolling is not None:
        rolling["body_from_imu"] = np.eye(4)
        stereo["rolling_shutter"] = rolling_shutter_metadata(
            args.rs_row_delay_fullres_us, args.rs_time_offset_ms, height / left_size[1])

    if not args.monocular:
        with open(args.out / "stereo.yaml", "w") as stream:
            yaml.safe_dump(stereo, stream, sort_keys=False)
    if not args.calib_yaml:
        with open(args.out / "calibration_official.yaml", "w") as stream:
            yaml.safe_dump(original_calibration, stream, sort_keys=False)

    write_mav0(args.out, stereo, timestamps, args.gt_tum, args,
               body_from_cam0, rolling,
               right_timestamps=None if args.monocular else [
                   int(right_frames[j]["frame_timestamps_ns"]) for j in right_indices])

    if upper:
        camera = camera_entry(upper)
        camera["T_body_from_cam"] = relative_transform(frames, upper, body_name)
        write_upper(args, upper, upper_video, matches, timestamps, camera,
                    stereo.get("rolling_shutter"))
        print("[cam2] Enable with --aux-camera 2 in the WorldCode VI profile")
    if rig_report is not None:
        rig_calibration.atomic_save(args.out / "rig_applied.json", rig_report)
    if engine is not None:
        online_rig.run_recording(engine, args.worldcode, timestamps[-1])
    if sentinel_report is not None:
        sentinel_consensus.atomic_save(args.out / "sentinel_applied.json", sentinel_report)
    print(f"[calib] body={body_name} baseline {baseline * 1000:.1f} mm, "
          f"image {width}x{height}")
    print(f"[done] dataset ready: {args.out}")
    print(f"       stereo: ./build/extras/tiger_vslam --euroc-dir "
          f"{args.out}/mav0 --image-mode auto --stereo-cycle --gui --autoplay")
    print(f"       mono:   ./build/extras/tiger_vslam --euroc-dir "
          f"{args.out}/mav0 --image-mode auto --monocular --gui --autoplay")
    return 0


if __name__ == "__main__":
    sys.exit(main())
