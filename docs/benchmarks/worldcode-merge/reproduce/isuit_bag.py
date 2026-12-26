#!/usr/bin/env python3
"""Prepare the recorded ISuit-V3 left-hand mono8 pair for this comparison.

Use the original ROS 1 header stamps. This fixture assumes the two 960x768
hand cameras and the IMU calibration format used by this specific recording.
The row time, offset and noise are test assumptions. No truth data is used.
"""

import argparse
import csv
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_worldcode as worldcode


def load_yaml(path):
    text = path.read_text()
    if text.startswith("%YAML:"):
        text = text.split("\n", 1)[1]
    return yaml.safe_load(text)


def sensor_inputs(rig, out):
    extrinsics = load_yaml(rig / "extrinsic.yaml")
    sensors = {"rolling_shutter": worldcode.rolling_shutter_metadata(19.02, -17.1, .5)}
    poses = []
    for side, name in enumerate(("ll", "lr")):
        suffix = "1" if side else ""
        params = load_yaml(rig / f"intrinsics{suffix}.yaml")["projection_parameters"]
        sensors[f"cam{side}"] = dict(intrinsics=[params[x] for x in ("mu", "mv", "u0", "v0")],
                                    distortion=[params[f"k{i}"] for i in range(2, 6)],
                                    resolution=[960, 768])
        pose = np.eye(4)
        rot = np.array(extrinsics["extrinsicRotation" + suffix])
        if np.linalg.det(rot) <= 0 or not np.allclose(rot.T @ rot, np.eye(3), atol=.001):
            raise ValueError("Invalid camera rotation")
        pose[:3, :3] = Rotation.from_matrix(rot).as_matrix()
        pose[:3, 3] = extrinsics["extrinsicTranslation" + suffix]
        poses.append(pose)
        source = ROOT / "config/fisheye_masks/ISuit-V3" / f"camera-rtsp-{name}-hand.png"
        mask = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise OSError(source)
        dest = out / f"mask{side}.png"
        if not cv2.imwrite(str(dest), cv2.resize(mask, (960, 768), interpolation=cv2.INTER_NEAREST)):
            raise OSError(dest)
        sensors[f"mask{side}"] = dest.name
    sensors["T_body_from_cam1"] = poses[1]
    return sensors, poses[0]


def decode(bag_path, rig, out):
    import rosbag

    out.mkdir(parents=True, exist_ok=False)
    sensors, left = sensor_inputs(rig, out)
    channels = ["/rtsp_ll_hand/image_raw", "/rtsp_lr_hand/image_raw"]
    records = [[], []]
    imu = []
    for i in range(2):
        (out / f"source-{i}").mkdir()

    def vector(msg):
        return [msg.x, msg.y, msg.z]

    with rosbag.Bag(str(bag_path)) as bag:
        for topic, msg, _ in bag.read_messages(topics=channels + ["/imu"]):
            stamp = msg.header.stamp.to_nsec()
            if topic == "/imu":
                imu.append((stamp, vector(msg.angular_velocity), vector(msg.linear_acceleration)))
                continue
            side = channels.index(topic)
            if (msg.encoding, msg.width, msg.height) != ("mono8", 960, 768):
                raise ValueError("Expected mono8 960x768 input")
            image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
            path = out / f"source-{side}" / f"{stamp}.png"
            if path.exists() or not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(path)
            records[side].append(dict(frame_timestamps_ns=stamp, path=path))
    pairs = worldcode.pair_frames_by_timestamp(*records)
    if (len(records[0]), len(records[1]), len(pairs), len(imu)) != (899, 886, 886, 6002):
        raise ValueError("This fixture expects the complete 29.5 s ISuit-V3 recording")
    clocks = []
    for side, channel in enumerate(("left", "right")):
        (out / channel).mkdir()
        selected = [records[side][pair[side]] for pair in pairs]
        clocks.append([entry["frame_timestamps_ns"] for entry in selected])
        for i, entry in enumerate(selected):
            (out / channel / f"{i:06d}.png").symlink_to(entry["path"])
    noise = dict(acc=.1, gyro=.01, acc_walk=.001, gyro_walk=.0001)
    inertial = dict(body_from_imu=np.eye(4), imu_rows=imu, noise=noise)
    worldcode.write_mav0(out, sensors, clocks[0], None, SimpleNamespace(monocular=False),
                         left, inertial, right_timestamps=clocks[1])


def subset(source, selection, out):
    """Replay the selected exposures in an older binary without a rate limiter."""
    with selection.open() as f:
        chosen = [(int(x["source_frame"]), int(x["timestamp_ns"])) for x in csv.DictReader(f)]
    if len(chosen) != 591 or any(a[0] >= b[0] for a, b in zip(chosen, chosen[1:])):
        raise ValueError("Expected 591 selected paired exposures")
    out.mkdir(parents=True, exist_ok=False)
    (out / "imu0").symlink_to(source / "imu0", target_is_directory=True)
    for channel in ("cam0", "cam1"):
        directory = out / channel
        directory.mkdir()
        for name in ("data", "sensor.yaml"):
            (directory / name).symlink_to(source / channel / name)
        header, *data = (source / channel / "data.csv").read_text().splitlines()
        if not all(0 <= i < len(data) and int(data[i].split(",")[0]) == stamp
                   for i, stamp in chosen):
            raise ValueError("Mismatched frame timestamps")
        lines = [header] + [data[i] for i, _ in chosen]
        (directory / "data.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bag = commands.add_parser("bag", help="decode this recording and prepare OUTPUT/mav0")
    bag.add_argument("path", type=Path)
    bag.add_argument("rig", type=Path)
    bag.add_argument("output", type=Path)
    old = commands.add_parser("subset", help="unmasked legacy comparison on the same exposures")
    old.add_argument("mav0", type=Path)
    old.add_argument("selection", type=Path)
    old.add_argument("output_mav0", type=Path)
    options = parser.parse_args()
    if options.command == "bag":
        decode(options.path, options.rig, options.output.resolve())
    else:
        subset(options.mav0.resolve(), options.selection, options.output_mav0.resolve())
