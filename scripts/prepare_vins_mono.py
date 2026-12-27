#!/usr/bin/env python3
"""Index raw mono8 + Imu ROS 1 bags using a VINS-Fusion pinhole rig."""
import argparse
import errno
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import sys
import tempfile

import numpy as np
import yaml

BASE = Path(__file__).resolve().parents[1] / 'config/vislam-accuracy-mono.yaml'


def opencv_yaml(path):
    text = path.read_text(encoding='utf-8-sig')
    if text.startswith('%YAML:1.0'):
        text = text.partition('\n')[2]
    return yaml.safe_load(text.replace('!!opencv-matrix', ''))


def read_calibration(path):
    c = opencv_yaml(path)
    if c['imu'] != 1 or c['num_of_cam'] != 1:
        raise ValueError('Expected one camera and one IMU')
    camera = opencv_yaml(path.parent / c['cam0_calib'])
    if camera['model_type'] != 'PINHOLE':
        raise ValueError('Expected a VINS PINHOLE calibration')
    if c['estimate_extrinsic'] not in (0, 1) or c['estimate_td'] not in (0, 1):
        raise ValueError('Expected calibrated body_T_cam0 and 0/1 estimation flags')
    transform = c['body_T_cam0']
    if (transform['rows'], transform['cols']) != (4, 4):
        raise ValueError('Expected 4x4 body_T_cam0')
    body = np.array(transform['data'], dtype=float).reshape(4, 4)
    r = body[:3, :3]
    if (not np.isfinite(body).all() or not np.allclose(body[3], [0, 0, 0, 1])
            or np.linalg.det(r) <= 0 or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)):
        raise ValueError('Invalid rigid transform body_T_cam0')
    size = [camera[k] for k in ('image_width', 'image_height')]
    if any(not isinstance(v, int) or v <= 0 for v in size) or size != [c['image_width'], c['image_height']]:
        raise ValueError('Inconsistent camera resolution')
    intrinsics = [float(camera['projection_parameters'][k]) for k in ('fx', 'fy', 'cx', 'cy')]
    distortion = [float(camera['distortion_parameters'][k]) for k in ('k1', 'k2', 'p1', 'p2')]
    if not np.isfinite(intrinsics + distortion).all() or min(intrinsics[:2]) <= 0:
        raise ValueError('Invalid camera intrinsics')
    if any(not isinstance(c[k], str) or not c[k] for k in ('image0_topic', 'imu_topic')):
        raise ValueError('Missing image0_topic or imu_topic')
    if c['image0_topic'] == c['imu_topic']:
        raise ValueError('Camera and IMU topics must differ')
    cam = dict(sensor_type='camera', rostopic=c['image0_topic'], camera_model='pinhole',
               resolution=size, intrinsics=intrinsics, distortion_model='radial-tangential',
               distortion_coefficients=distortion,
               T_BS=dict(rows=4, cols=4, data=body.flatten().tolist()))
    imu = dict(sensor_type='imu', rostopic=c['imu_topic'],
               T_BS=dict(rows=4, cols=4, data=np.eye(4).flatten().tolist()))
    for name, key in [('gyroscope_noise_density', 'gyr_n'), ('accelerometer_noise_density', 'acc_n'),
                      ('gyroscope_random_walk', 'gyr_w'), ('accelerometer_random_walk', 'acc_w'),
                      ('gravity_magnitude', 'g_norm')]:
        imu[name] = float(c[key])
        if not math.isfinite(imu[name]) or imu[name] <= 0:
            raise ValueError('Invalid ' + key)
    backend = yaml.safe_load(BASE.read_text())
    extrinsic, clock = bool(c['estimate_extrinsic']), bool(c['estimate_td'])
    backend.update(time_offset=float(c['td']), image_rate_hz=float(c.get('freq', 0)),
                   mono_stationary_start=True, gravity_magnitude=imu['gravity_magnitude'],
                   online_calibration=extrinsic or clock, estimate_time_offset=clock,
                   estimate_extrinsic_rotation=extrinsic, estimate_extrinsic_translation=extrinsic)
    if not (abs(backend['time_offset']) <= 1 and 0 <= backend['image_rate_hz'] < math.inf):
        raise ValueError('Invalid td or freq')
    return cam, imu, backend


def payload_offset(stream, position, serialized, image):
    """Convert the rosbag v2 (chunk, in-chunk record) position into a byte range."""
    def record(offset):
        stream.seek(offset)
        length, = struct.unpack('<I', stream.read(4))
        if length > 65536:
            raise ValueError('Invalid bag record header')
        header = stream.read(length)
        size, = struct.unpack('<I', stream.read(4))
        return stream.tell(), size, header

    chunk, relative = position
    start, total, header = record(chunk)
    if b'\x10\x00\x00\x00compression=none' not in header:
        raise ValueError('Direct indexing requires uncompressed ROS 1 bag chunks')
    message, size, _ = record(start + relative)
    # Image.data is the final field. Verify bytes on disk as well as the
    # decoded shape so no bag metadata or row padding becomes a pixel.
    if size != len(serialized) or message + size > start + total or stream.read(size) != serialized:
        raise ValueError('Inconsistent ROS Image record position')
    return message + size - len(image.data)


def index_bag(source, root, cam, imu, backend):
    try:
        import genpy
        import rosbag
        from sensor_msgs.msg import Image, Imu
    except ImportError as exc:
        raise RuntimeError('ROS 1 Python packages required. Source /opt/ros/noetic/setup.bash first.') from exc
    try:
        with rosbag.Bag(str(source), 'r') as bag:
            return index_messages(bag, source, root, cam, imu, backend, Image, Imu)
    except (rosbag.ROSBagException, genpy.DeserializationError) as exc:
        raise ValueError(f'Cannot read {source}: {exc}') from exc


def index_messages(bag, source, root, cam, imu, backend, image_type, imu_type):
    camera, inertial = cam['rostopic'], imu['rostopic']
    times = {camera: [], inertial: []}
    for name in ('cam0', 'imu0'):
        (root / name).mkdir()
    with source.open('rb') as stream, \
            (root / 'cam0/data.csv').open('w') as images, (root / 'imu0/data.csv').open('w') as packets:
        if bag.version != 200 or bag.get_compression_info().compression != 'none':
            raise ValueError('Expected an uncompressed ROS 1 bag v2.0')
        print('#timestamp [ns],mono8:byte_offset', file=images)
        print('#timestamp [ns],wx,wy,wz,ax,ay,az', file=packets)
        for topic, raw, _ in bag.read_messages(topics=list(times), raw=True):
            kind, data, md5, pos, _ = raw
            cls = image_type if topic == camera else imu_type
            if kind != cls._type or md5 != cls._md5sum:
                raise ValueError(f'{topic}: expected {cls._type}, got {kind}')
            msg = cls().deserialize(data)
            stamp = msg.header.stamp.to_nsec()
            if stamp <= 0 or (times[topic] and stamp <= times[topic][-1]):
                raise ValueError(f'{topic}: missing or non-increasing header.stamp at {stamp}')
            times[topic].append(stamp)
            if topic == camera:
                if (msg.encoding != 'mono8' or msg.step != msg.width or
                        [msg.width, msg.height] != cam['resolution'] or len(msg.data) != msg.step * msg.height):
                    raise ValueError(f'{topic}: expected packed mono8 at {cam["resolution"]}, '
                                     f'got {msg.encoding} {msg.width}x{msg.height}, step {msg.step}')
                offset = payload_offset(stream, pos, data, msg)
                print(f'{stamp},mono8:{offset}', file=images)
            else:
                w, a = msg.angular_velocity, msg.linear_acceleration
                values = w.x, w.y, w.z, a.x, a.y, a.z
                if not all(map(math.isfinite, values)):
                    raise ValueError(f'{topic}: nonfinite sample at {stamp}')
                print(stamp, *values, sep=',', file=packets)
    summary = {}
    for name, sensor in [('cam0', cam), ('imu0', imu)]:
        stamps = times[sensor['rostopic']]
        if len(stamps) < 2:
            raise ValueError(f"Missing or insufficient measurements for {sensor['rostopic']}")
        intervals = [b - a for a, b in zip(stamps, stamps[1:])]
        sensor['rate_hz'] = round(1e9 / statistics.median(intervals))
        # A pair of 100 Hz intervals can arrive together. Permit 0.5 ms
        # of jitter at the two-period boundary without retiming any sample.
        if name == 'imu0' and sensor['rate_hz'] == 100:
            sensor['timestamp_jitter_ns'] = 500000
        summary[name] = dict(count=len(stamps), first_ns=stamps[0], last_ns=stamps[-1],
                             max_gap_ns=max(intervals), rate_hz=sensor['rate_hz'])
        (root / name / 'sensor.yaml').write_text(
            yaml.safe_dump(sensor, default_flow_style=None, sort_keys=False, width=1000))
    td = round(backend['time_offset'] * 1e9)
    if times[camera][-1] + td < times[inertial][0] or times[camera][0] + td > times[inertial][-1]:
        raise ValueError('No overlap between camera and IMU header clocks')
    (root / 'cam0/data.mono8').symlink_to(source)
    (root / 'vislam.yaml').write_text(yaml.safe_dump(backend, sort_keys=False))
    vehicle = dict(backend, vehicle_motion=True, vehicle_ground=True,
                   track_outliers=True, mono_scale_window_s=6.)
    (root / 'vislam-vehicle.yaml').write_text(yaml.safe_dump(vehicle, sort_keys=False))
    return summary


def prepare(bag, config, cache):
    source = bag.resolve(strict=True)
    stats = source.stat()
    sensors = read_calibration(config)
    # Changing the bag, calibration, or adapter creates a separate small
    # index. Never edit the source or replace a previous run's inputs.
    inputs = dict(bag=str(source), size=stats.st_size, mtime_ns=stats.st_mtime_ns,
                  calibration=sensors, adapter=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
    target = cache.resolve() / (bag.stem + '-' + key)
    root = target / 'mav0'
    if target.exists():
        if not all((root / item).is_file() for item in ('cam0/data.csv', 'cam0/sensor.yaml',
                   'imu0/data.csv', 'imu0/sensor.yaml', 'vislam.yaml',
                   'vislam-vehicle.yaml', 'index.json')) or \
                (root / 'cam0/data.mono8').resolve() != source:
            raise ValueError(f'Incomplete index at {root}. Choose a fresh --cache-dir.')
        return root
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / 'index'
        out = stage / 'mav0'
        out.mkdir(parents=True)
        summary = index_bag(source, out, *sensors)
        final = source.stat()
        if (final.st_mtime_ns, final.st_size, final.st_ino) != (stats.st_mtime_ns, stats.st_size, stats.st_ino):
            raise ValueError('Source bag changed during indexing')
        summary.update(bag=str(source), calibration_file=str(config.resolve()), time_source='header.stamp')
        (out / 'index.json').write_text(json.dumps(summary, indent=2) + '\n')
        try:
            stage.rename(target)
        except OSError as exc:
            # A second GUI or headless run may have published the same
            # immutable index while we were reading the recording.
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not (root / 'index.json').is_file():
                raise
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('config', type=Path)
    parser.add_argument('--cache-dir', type=Path, default=Path('results/datasets/vins-mono'))
    args = parser.parse_args()
    try:
        print(prepare(args.bag, args.config, args.cache_dir))
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, yaml.YAMLError, struct.error) as err:
        parser.error(str(err))


if __name__ == '__main__':
    main()
