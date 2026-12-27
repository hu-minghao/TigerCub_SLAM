#!/usr/bin/env python3
"""Small generated ROS 1 recordings, including misleading topic names."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from prepare_vins_mono import prepare, read_calibration

try:
    import genpy
    import rosbag
    from sensor_msgs.msg import Image, Imu
except ImportError:
    rosbag = None


class VinsMono(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = self.root / 'vins.yaml'
        self.cam = self.root / 'pinhole.yaml'
        self.bag = self.root / 'record 1.bag'
        self.cfg.write_text("""%YAML:1.0
imu: 1
num_of_cam: 1
image0_topic: "/compressed_image"
imu_topic: "/imu/data_ros2"
cam0_calib: "pinhole.yaml"
image_width: 4
image_height: 3
estimate_extrinsic: 1
body_T_cam0: !!opencv-matrix
  rows: 4
  cols: 4
  dt: d
  data: [0, 0, 1, 0.03, -1, 0, 0, -0.10, 0, -1, 0, 0.03, 0, 0, 0, 1]
acc_n: 0.008
gyr_n: 0.0005
acc_w: 0.00005
gyr_w: 0.000001
g_norm: 9.81007
estimate_td: 1
td: -0.01
freq: 15
""")
        self.cam.write_text("""%YAML:1.0
---
model_type: PINHOLE
image_width: 4
image_height: 3
distortion_parameters: {k1: 0.01, k2: 0, p1: 0, p2: 0}
projection_parameters: {fx: 3.1, fy: 3.2, cx: 2, cy: 1.5}
""")

    def test_validate_rig_and_unsupported_modes(self):
        original = self.cfg.read_text()
        for a, b in [('0, 0, 1, 0.03', '0, 0, -1, 0.03'), ('num_of_cam: 1', 'num_of_cam: 2'),
                     ('estimate_extrinsic: 1', 'estimate_extrinsic: 2'),
                     ('/compressed_image', '/imu/data_ros2'),
                     ('gyr_n: 0.0005', 'gyr_n: 0'), ('image_width: 4', 'image_width: 8')]:
            self.cfg.write_text(original.replace(a, b))
            with self.assertRaises(ValueError):
                read_calibration(self.cfg)

    def record(self, encoding='mono8', duplicate=False, compression='none'):
        with rosbag.Bag(str(self.bag), 'w', compression=compression, chunk_threshold=400) as out:
            for i in range(14):
                m = Imu()
                m.header.stamp = genpy.Time(1769561516, i * 10000000 + 3)
                m.angular_velocity.y = i * .125
                m.linear_acceleration.z = 9.8
                out.write('/imu/data_ros2', m, genpy.Time(1769561516, i * 10000000 + 10000))
                if i in (2, 6, 10):
                    image = Image(width=4, height=3, encoding=encoding, step=4,
                                  data=bytes(range(i, i + 12)))
                    image.header.stamp = genpy.Time(1769561516, (2 if duplicate else i) * 10000000 + 7)
                    out.write('/compressed_image', image, genpy.Time(1769561516, i * 10000000 + 90000000))

    @unittest.skipUnless(rosbag, 'ROS 1 unavailable')
    def test_index_time_noise_and_cache(self):
        self.record()
        cache = self.root / 'cache'
        path = prepare(self.bag, self.cfg, cache)
        cam = yaml.safe_load((path / 'cam0/sensor.yaml').read_text())
        self.assertEqual(cam['intrinsics'], [3.1, 3.2, 2, 1.5])
        self.assertEqual(cam['T_BS']['data'][:8], [0, 0, 1, .03, -1, 0, 0, -.10])
        imu = yaml.safe_load((path / 'imu0/sensor.yaml').read_text())
        self.assertEqual(imu['accelerometer_random_walk'], .00005)
        self.assertEqual(imu['gyroscope_noise_density'], .0005)
        cfg = yaml.safe_load((path / 'vislam.yaml').read_text())
        self.assertTrue(cfg['estimate_extrinsic_translation'] and cfg['estimate_extrinsic_rotation'])
        self.assertTrue(cfg['online_calibration'] and cfg['estimate_time_offset'])
        self.assertEqual(cfg['time_offset'], -.01)
        self.assertEqual(cfg['image_rate_hz'], 15)
        self.assertTrue(cfg['mono_stationary_start'])
        self.assertFalse(cfg.get('vehicle_motion', False))
        vehicle = yaml.safe_load((path / 'vislam-vehicle.yaml').read_text())
        self.assertTrue(vehicle['vehicle_motion'] and vehicle['vehicle_ground'])
        self.assertEqual(vehicle['time_offset'], cfg['time_offset'])
        self.assertEqual(vehicle['gravity_magnitude'], imu['gravity_magnitude'])
        self.assertEqual(imu['timestamp_jitter_ns'], 500000)
        self.assertTrue(os.path.samefile(path / 'cam0/data.mono8', self.bag))
        rows = (path / 'cam0/data.csv').read_text().splitlines()[1:]
        self.assertEqual(len(rows), 3)
        with self.bag.open('rb') as f:
            for i, row in zip((2, 6, 10), rows):
                stamp, offset = row.split(',mono8:')
                self.assertEqual(int(stamp), 1769561516000000007 + i * 10000000)
                f.seek(int(offset))
                self.assertEqual(f.read(12), bytes(range(i, i + 12)))
        row = (path / 'imu0/data.csv').read_text().splitlines()[3].split(',')
        self.assertEqual(int(row[0]), 1769561516020000003)
        self.assertEqual([float(v) for v in row[1:]], [0, .25, 0, 0, 0, 9.8])
        self.assertEqual(prepare(self.bag, self.cfg, cache), path)
        self.cfg.write_text(self.cfg.read_text().replace('estimate_td: 1', 'estimate_td: 0'))
        changed = prepare(self.bag, self.cfg, cache)
        self.assertNotEqual(changed, path)
        cfg = yaml.safe_load((changed / 'vislam.yaml').read_text())
        self.assertFalse(cfg['estimate_time_offset'])
        self.assertTrue(cfg['online_calibration'])
        self.cfg.write_text(self.cfg.read_text().replace('estimate_extrinsic: 1', 'estimate_extrinsic: 0'))
        fixed = prepare(self.bag, self.cfg, cache)
        cfg = yaml.safe_load((fixed / 'vislam-vehicle.yaml').read_text())
        self.assertFalse(cfg['estimate_extrinsic_rotation'])
        self.assertFalse(cfg['estimate_extrinsic_translation'])
        self.assertFalse(cfg['online_calibration'])

    @unittest.skipUnless(rosbag, 'ROS 1 unavailable')
    def test_live_bag_avoids_first_orb_driver_probe(self):
        self.record()
        probe = self.root / 'runtime probe'
        probe.write_text('#!/bin/bash\necho "${OPENCV_OPENCL_RUNTIME-unset}"\n')
        probe.chmod(0o755)
        env = dict(os.environ, TIGER_VSLAM_BIN=str(probe),
                   TIGER_VINS_CACHE_DIR=str(self.root / 'cache'))
        env.pop('OPENCV_OPENCL_RUNTIME', None)
        env.pop('OPENCV_OPENCL_DEVICE', None)

        def runtime(*flags):
            return subprocess.check_output(
                [SCRIPTS / 'run_vislam_accuracy.sh', '--vins-mono', self.cfg, *flags,
                 '--check-config', self.bag, self.root / 'unused'],
                env=env, text=True, timeout=20, stderr=subprocess.PIPE).strip()

        gui = ('--vehicle-ground', '--gui', '--online-only', '--loop-model', 'off',
               '--no-revisits')
        self.assertEqual(runtime(*gui), 'disabled')
        self.assertEqual(runtime('--vehicle-ground'), 'disabled')
        self.assertEqual(runtime('--offline-imu', '--history-mode', 'async'), 'unset')
        self.assertEqual(runtime('--no-realtime-priority'), 'unset')
        self.assertEqual(runtime('--history-mode', 'sync'), 'unset')
        env['OPENCV_OPENCL_DEVICE'] = 'custom-device'
        self.assertEqual(runtime(*gui), 'unset')
        del env['OPENCV_OPENCL_DEVICE']
        env['OPENCV_OPENCL_RUNTIME'] = 'explicit-runtime'
        self.assertEqual(runtime(*gui), 'explicit-runtime')

    @unittest.skipUnless(rosbag, 'ROS 1 unavailable')
    @unittest.skipUnless(os.environ.get('TIGER_VSLAM_BIN'), 'CLI target unavailable')
    def test_driver_selects_vi_and_honors_sensor_overrides(self):
        self.record()
        output = self.root / 'unused'
        cache = self.root / 'custom cache'

        def check(*options):
            run = subprocess.run(
                [SCRIPTS / 'run_vislam_accuracy.sh', '--vins-mono', self.cfg,
                 *options, '--check-config', self.bag, output],
                env=dict(os.environ, TIGER_VINS_CACHE_DIR=str(cache)),
                capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertFalse(output.exists())
            self.assertTrue(cache.is_dir())
            return dict(token.split('=', 1) for token in run.stdout.split() if '=' in token)

        opts = check('--vehicle-ground')
        for name, expected in dict(camera='mono', online_vislam='true', imu_solver='multiview',
                                   vi_final_policy='auto',
                                   loop_model='4dof', estimate_time_offset='true',
                                   estimate_extrinsic_rotation='true', mono_stationary_start='true',
                                   image_rate_hz='15', gravity_magnitude='9.81007',
                                   vehicle_motion='true', vehicle_ground='true',
                                   mono_map_matching='true', spatial_keyframes='true').items():
            self.assertEqual(opts[name], expected)
        opts = check('--online-only', '--image-rate-hz', '0', '--fixed-imu-offset',
                     '--imu-offset-s', '.015')
        self.assertEqual(opts['imu_solver'], 'off')
        self.assertEqual(opts['estimate_time_offset'], 'false')
        self.assertEqual(opts['imu_offset_s'], '0.015')
        self.assertEqual(opts['image_rate_hz'], '0')
        self.assertEqual(opts['vehicle_ground'], 'false')
        self.assertEqual(opts['vehicle_motion'], 'false')
        self.assertEqual(check('--vehicle-ground', '--final-policy', 'always')['vi_final_policy'],
                         'always')
        self.assertEqual(check('--vehicle-ground', '--final-policy', 'on-loop')['vi_final_policy'],
                         'on-loop')
        rtk = self.root / 'rtk_trj.txt'
        rtk.write_text('1 0 0 0\n2 1 0 0\n3 1 1 0\n')
        self.assertEqual(check('--vehicle-ground', '--rtk-reference', self.root,
                               '--loop-model', 'off', '--final-policy', 'auto')['loop_model'], 'off')
        self.assertEqual(check('--vehicle-ground', '--online-only')['vi_final_policy'], 'off')
        self.assertEqual(check('--vehicle-ground', '--loop-model', 'off')['vi_revisits'], 'true')
        self.assertEqual(check('--vehicle-ground', '--loop-model', 'off',
                               '--no-revisits')['vi_revisits'], 'false')
        self.assertEqual(check('--vehicle-ground', '--no-mono-map-matching')
                         ['mono_map_matching'], 'false')
        self.assertEqual(check('--vehicle-ground', '--no-spatial-keyframes')
                         ['spatial_keyframes'], 'false')
        self.assertEqual(check('--vehicle-ground', '--loop-model', 'off',
                               '--no-revisits', '--mono-map-matching')['mono_map_matching'], 'true')
        self.assertEqual(len(list(cache.iterdir())), 1)

    @unittest.skipUnless(rosbag, 'ROS 1 unavailable')
    def test_bad_bag_does_not_publish_a_partial_index(self):
        cache = self.root / 'cache'
        self.bag.write_bytes(b'bad recording\n')
        with self.assertRaises(ValueError):
            prepare(self.bag, self.cfg, cache)
        self.assertFalse(list(cache.iterdir()))

    @unittest.skipUnless(rosbag, 'ROS 1 unavailable')
    def test_reject_wrong_type_clock_and_compression(self):
        for args in [dict(encoding='rgb8'), dict(duplicate=True), dict(compression='bz2')]:
            self.record(**args)
            with self.assertRaises(ValueError):
                prepare(self.bag, self.cfg, self.root / 'cache')


if __name__ == '__main__':
    unittest.main()
