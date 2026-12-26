#!/usr/bin/env python3
"""Build three paired, controlled KB4 stress inputs from TUM VI Room1 or Room3 512_16.

The reference pose and IMU are unchanged. The simulation imposes rotational
readout skew only, then adds either one or four moving, textured planes.
No truth pose is read. This is an engineering sensitivity test, not recorded
rolling-shutter ground truth. Run from a new output path on the same machine.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml


def records(path):
    with path.open() as stream:
        return [row for row in csv.reader(stream) if row and not row[0].startswith('#')]


def radius(theta, k):
    t = theta * theta
    return theta * (1 + t * (k[0] + t * (k[1] + t * (k[2] + t * k[3]))))


def kb4_rays(intrinsics, distortion):
    fx, fy, cx, cy = intrinsics
    y, x = np.indices((512, 512), dtype=np.float64)
    x, y = (x - cx) / fx, (y - cy) / fy
    r = np.hypot(x, y)
    theta = r.copy()
    k = distortion
    for _ in range(8):
        t = theta * theta
        slope = 1 + t * (3*k[0] + t * (5*k[1] + t * (7*k[2] + t * 9*k[3])))
        theta -= (radius(theta, k) - r) / slope
    if np.abs(radius(theta, k) - r).max() > 1.e-7:
        raise ValueError('Invalid KB4 inversion')
    f = np.sin(theta) / np.maximum(r, 1.e-12)
    return np.stack((x * f, y * f, np.cos(theta)), axis=-1).astype(np.float32)


def scene(centred, intrinsics, distortion):
    x, y, z = centred.transpose(2, 0, 1)
    fx, fy, cx, cy = intrinsics
    r = np.sqrt(x*x + y*y)
    f = radius(np.arctan2(r, z), distortion) / np.maximum(r, 1.e-12)
    return fx*f*x + cx, fy*f*y + cy


def occlude(image, centred, camera, left, relative, row_time, texture):
    # Intersect both cameras' rays with the same plane in centre-time cam0.
    rotation = left[:3, :3].T @ camera[:3, :3]
    origin = (relative @ camera[:3, 3] - left[:3, 3]) @ left[:3, :3]
    d = centred @ rotation.T
    depth = (.95 - origin[:, 2:3]) / np.maximum(d[:, :, 2], .1)
    t = row_time[:, None]
    cx = .68 * np.sin(2.4*t) + .18 * np.cos(5.1*t)
    cy = .34 * np.cos(1.8*t)
    u = (depth*d[:, :, 0] + origin[:, 0:1] - cx) * 176 + 102
    v = (depth*d[:, :, 1] + origin[:, 1:2] - cy) * 176 + 97
    inside = (d[:, :, 2] > .1) & (u >= 0) & (u <= 204) & (v >= 0) & (v <= 194)
    layer = cv2.remap(texture, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
    rendered = image.copy()
    rendered[inside] = layer[inside]
    return rendered, float(inside.mean())


def crowd(image, centred, camera, left, relative, row_time, textures):
    """Composite four trajectories back-to-front in the centre-time cam0 frame."""
    rotation = left[:3, :3].T @ camera[:3, :3]
    origin = (relative @ camera[:3, 3] - left[:3, 3]) @ left[:3, :3]
    rays = centred @ rotation.T
    t = row_time[:, None]
    rendered = image.copy()
    visible = np.zeros(image.shape, dtype=np.uint8)
    # Depth (m), horizontal centre, motion amplitude, angular rate and phase,
    # vertical centre. The near layers occlude the far layers in both cameras.
    objects = [(1.72, -.53, .88, 1.24, .31, -.52),
               (1.36,  .53, .91, 1.53, 2.79, .55),
               (1.09,  .58, .86, 1.79, 1.05, -.59),
               ( .83, -.62, .91, 2.07, 4.91, .49)]
    for i, (z, bx, amp, omega, phase, by) in enumerate(objects):
        depth = (z - origin[:, 2:3]) / np.maximum(rays[:, :, 2], .1)
        cx = z * (bx + amp*np.sin(omega*t + phase))
        cy = z * (by + .26*np.cos((omega + .33)*t + phase))
        scale = 168 / z
        u = (depth*rays[:, :, 0] + origin[:, 0:1] - cx) * scale + 102
        v = (depth*rays[:, :, 1] + origin[:, 1:2] - cy) * scale + 97
        inside = ((rays[:, :, 2] > .1) & (u >= 0) & (u <= 204) & (v >= 0) & (v <= 194))
        layer = cv2.remap(textures[i], u.astype(np.float32), v.astype(np.float32),
                          cv2.INTER_LINEAR)
        rendered[inside] = layer[inside]
        visible[inside] = i+1
    return rendered, float(np.mean(visible != 0)), int(np.count_nonzero(np.unique(visible)))


def generate(source, output, delay_us=60.):
    if not np.isfinite(delay_us) or not 0 < delay_us < 90:
        raise ValueError('Use positive readout shorter than a frame')
    cv2.setNumThreads(1)
    cameras = [source / name for name in ('cam0', 'cam1')]
    cal = [yaml.safe_load((p/'sensor.yaml').read_text()) for p in cameras]
    for c in cal:
        if c['resolution'] != [512, 512] or c['distortion_model'] != 'equidistant':
            raise ValueError('Expected TUM VI 512x512 KB4 data')
    frames = [records(p/'data.csv') for p in cameras]
    if (len(frames[0]) != 2821 or
            [r[0] for r in frames[0]] != [r[0] for r in frames[1]]):
        raise ValueError('Expected the complete paired Room1 or Room3 sequence')
    epoch = int(frames[0][0][0])
    imu = records(source / 'imu0/data.csv')
    imu_t = np.array([int(r[0]) - epoch for r in imu]) * 1.e-9
    gyro = np.array([r[1:4] for r in imu], dtype=float)
    if np.any(np.diff(imu_t) <= 0) or np.diff(imu_t).max() > .02:
        raise ValueError('Expected continuous monotonic IMU')
    transforms = [np.asarray(c['T_BS']['data']).reshape((4, 4)) for c in cal]
    intervals = [(12, 30), (51, 69), (92, 116)]
    texture = np.random.RandomState(20261225).randint(10, 161, (65, 69)).astype('uint8')
    texture = cv2.resize(texture, (205, 195), interpolation=cv2.INTER_LINEAR)
    textures = [cv2.resize(np.random.RandomState(20261226+i).randint(
        10, 161, (65, 69)).astype('uint8'), (205, 195), interpolation=cv2.INTER_LINEAR)
        for i in range(4)]
    output.mkdir(parents=True, exist_ok=False)
    destinations = [output / variant / 'mav0' for variant in ('readout', 'moving', 'crowd')]
    for d in destinations:
        d.mkdir(parents=True)
        for name in ('imu0', 'state_groundtruth_estimate0'):
            (d/name).symlink_to((source/name).resolve(), target_is_directory=True)
    report = dict(delay_us=delay_us, moving_intervals_s=intervals, cameras=[])
    for side, camera in enumerate(cameras):
        print('Preparing', camera.name, flush=True)
        sensor = cal[side]
        for d in destinations:
            c = d/camera.name
            (c/'data').mkdir(parents=True)
            # Keep T_BS on one line for the repository's calibration reader.
            (c/'sensor.yaml').write_text((camera/'sensor.yaml').read_text().rstrip() +
                                         f'\nrow_delay: {delay_us*1.e-6}\ntime_offset: 0.0\n')
            for file in ('data.csv', 'exposure.csv'):
                shutil.copyfile(camera/file, c/file)
        k, dist = sensor['intrinsics'], sensor['distortion_coefficients']
        rays = kb4_rays(k, dist)
        cy = k[3]
        bc = transforms[side][:3, :3]
        dt = (np.arange(512) - cy) * delay_us * 1.e-6
        baseline_y, baseline_x = np.indices((512, 512), dtype=np.float32)
        px, cover, multi_area, count = [], [], [], []
        for stamp, name in frames[side]:
            if Path(name).name != name:
                raise ValueError('Expected bare filenames')
            t = (int(stamp) - epoch) * 1.e-9
            # Midpoint angular rate over a short exposure. The renderer uses a
            # dense forward projection rather than the tracker's inverse mesh.
            rate = np.column_stack([np.interp(t + dt*.5, imu_t, w) for w in gyro.T])
            relative = Rotation.from_rotvec(dt[:, None] * rate).as_matrix()
            r = (bc.T @ relative @ bc).astype('float32')
            centred = rays @ r.transpose(0, 2, 1)
            x, y = scene(centred, k, dist)
            px.append(np.sqrt((x-baseline_x)**2 + (y-baseline_y)**2).max())
            src = cv2.imread(str(camera/'data'/name), cv2.IMREAD_GRAYSCALE)
            if src is None or src.shape != (512, 512):
                raise ValueError(name)
            image = cv2.remap(src, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            plain, moving, multiple = [d/camera.name/'data'/name for d in destinations]
            if not cv2.imwrite(str(plain), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(plain)
            if any(start <= t < end for start, end in intervals):
                perturbed, area = occlude(image, centred, transforms[side], transforms[0],
                                          relative, t + dt, texture)
                cover.append(area)
                if not cv2.imwrite(str(moving), perturbed, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(moving)
                busy, ratio, objects = crowd(image, centred, transforms[side], transforms[0],
                                             relative, t + dt, textures)
                multi_area.append(ratio)
                count.append(objects)
                if not cv2.imwrite(str(multiple), busy, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(multiple)
            else:
                os.link(plain, moving)
                os.link(plain, multiple)
        summary = dict(frames=len(px), max_displacement_p50_p95_max_px=np.percentile(
            px, [50, 95, 100]).tolist(), frames_with_plane=len(cover),
            plane_area_p05_p50_p95=np.percentile(cover, [5, 50, 95]).tolist(),
            crowd_area_p05_p50_p95=np.percentile(multi_area, [5, 50, 95]).tolist(),
            all_four_visible=count.count(4))
        print(summary, flush=True)
        report['cameras'].append(summary)
    (output/'settings.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mav0', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--row-delay-us', type=float, default=60.)
    options = parser.parse_args()
    generate(options.mav0, options.output, options.row_delay_us)
