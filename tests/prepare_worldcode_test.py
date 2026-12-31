"""Unit checks for the TARS worldcode adapter geometry helpers."""
import importlib.util
import contextlib
import io
import json
import sys
import tempfile
from unittest import mock
from types import SimpleNamespace

import yaml
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "prepare_worldcode", ROOT / "scripts/prepare_worldcode.py")
wc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wc)


def rotation(rx, ry, rz):
    def axis(angle, vector):
        vector = np.asarray(vector, dtype=float)
        x, y, z = vector
        k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
    return axis(rz, [0, 0, 1]) @ axis(ry, [0, 1, 0]) @ axis(rx, [1, 0, 0])


def quaternion_wxyz(R):
    return [float(v) for v in wc.matrix_to_quaternion_wxyz(R)]


def test_optional_imu_correction():
    device = "ISuit-V3-01350F61"
    name = "gripper-left-imu"
    calibration = {"alias": device, "sensors": {"imu": [{"name": name, "calibration": {}}]}}
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / f"worldcode_{device}_2026-10-28-15-13-58"
        (root / "datacore_record").mkdir(parents=True)
        (root / "datacore_record/left_imu.record").touch()
        path = root / "profile.yaml"
        profile = {"device": device, "sensors": {
            name: {"gyro_matrix": [[1, .02, 0], [0, 1, 0], [0, 0, .99]],
                   "accel_bias": [.1, -.2, .3]}, "gripper-right-imu": {}}}
        path.write_text(yaml.safe_dump(profile))
        raw = np.array([101, 111]), np.array([[1., 2., 3.], [4., 0., 0.]]), np.ones((2, 3))
        with mock.patch.object(wc, "read_imu_record", return_value=raw):
            def read(p):
                args = SimpleNamespace(imu_correction=p)
                return wc.build_imu(args, root, calibration, {}, name, "left-hand")["imu_rows"]
            assert read(None)[0] == (101, [1., 2., 3.], [1., 1., 1.])
            rows = read(path)
            assert [r[0] for r in rows] == [101, 111]
            np.testing.assert_allclose(rows[0][1], [1.04, 2., 2.97])
            np.testing.assert_allclose(rows[1][2], [.9, 1.2, .7])
        matrix, bias = wc.read_imu_correction(path, root, calibration, "gripper-right-imu")
        np.testing.assert_array_equal(matrix, np.eye(3))
        np.testing.assert_array_equal(bias, np.zeros(3))
        for bad in ({"alias": "another"}, {}):
            with np.testing.assert_raises(ValueError):
                wc.read_imu_correction(path, root, bad, name)
        with np.testing.assert_raises(ValueError):
            wc.read_imu_correction(path, root.with_name(root.name.replace("01350F61", "1234ABCD")),
                                   calibration, name)
        for params in ({"accel_bias": [0, 1]}, {"accel_bias": [0, 1, float("nan")]},
                       {"gyro_matrix": np.zeros((3, 3)).tolist()}, {"gyro_matrix": [1, 2, 3]},
                       {"acc_bias": [0, 0, 0]}):
            profile["sensors"][name] = params
            path.write_text(yaml.safe_dump(profile))
            with np.testing.assert_raises(ValueError):
                wc.read_imu_correction(path, root, calibration, name)


def test_body_frame_is_imu():
    # Mirrors the official ISuit-V3 chain: IMU/right camera parented to left.
    left = {
        "ParentName": "left",
        "Ext": {"Rotation": [1, 0, 0, 0], "Translation": [0, 0, 0]},
    }
    imu_ext = rotation(0.1, -0.2, 0.3)
    imu = {
        "ParentName": "left",
        "Ext": {"Rotation": quaternion_wxyz(imu_ext),
                "Translation": [0.01, -0.02, -0.04]},
    }
    right_ext = rotation(0.001, 0.01, -0.002)
    right = {
        "ParentName": "left",
        "Ext": {"Rotation": quaternion_wxyz(right_ext),
                "Translation": [0.06, -0.001, 0.0]},
    }
    frames = {"left": left, "imu": imu, "right": right}
    left_from_imu = wc.relative_transform(frames, "imu", "left")
    imu_from_left = wc.relative_transform(frames, "left", "imu")
    np.testing.assert_allclose(left_from_imu @ imu_from_left,
                               np.eye(4), atol=1e-12)
    left_from_right = wc.relative_transform(frames, "right", "left")
    imu_from_right = wc.relative_transform(frames, "right", "imu")
    np.testing.assert_allclose(imu_from_right,
                               imu_from_left @ left_from_right, atol=1e-12)


def test_camera_truth_maps_to_body():
    t_bc = np.eye(4)
    t_bc[:3, :3] = rotation(0.2, -0.1, 0.4)
    t_bc[:3, 3] = [-0.008, -0.010, -0.038]
    t_cb = np.linalg.inv(t_bc)
    r_c = rotation(0.7, 0.1, -0.5)
    p_c = np.array([0.19, 0.43, 0.54])
    p_b, r_b = wc.body_pose_from_camera_center(p_c, r_c, t_cb)
    t_rc = np.eye(4)
    t_rc[:3, :3] = r_c
    t_rc[:3, 3] = p_c
    t_rb = t_rc @ t_cb
    np.testing.assert_allclose(p_b, t_rb[:3, 3], atol=1e-12)
    np.testing.assert_allclose(r_b, t_rb[:3, :3], atol=1e-12)
    # Round trip through the quaternion helper used for mav0 output.
    q_wxyz = wc.matrix_to_quaternion_wxyz(r_b)
    np.testing.assert_allclose(wc.quaternion_wxyz_to_matrix(q_wxyz),
                               r_b, atol=1e-12)


def test_rolling_shutter_metadata():
    for scale in (1., .5, .25):
        timing = wc.rolling_shutter_metadata(19.02, -17.1, scale)
        np.testing.assert_allclose(timing["row_delay_s"] * scale, 19.02e-6)
        np.testing.assert_allclose(timing["time_offset_s"], -.0171)
        np.testing.assert_equal(timing["T_body_from_imu"], np.eye(4))
        with tempfile.TemporaryDirectory() as tmp:
            cam = {"intrinsics": [200, 200, 320, 240], "resolution": [640, 480],
                   "distortion": [0] * 4, "T_body_from_cam": np.eye(4)}
            wc.write_camera_sensor(Path(tmp), cam, timing)
            sensor = yaml.safe_load((Path(tmp) / "sensor.yaml").read_text())
            assert sensor["row_delay"] == timing["row_delay_s"]
            assert sensor["time_offset"] == timing["time_offset_s"]


def test_worldcode_name():
    sn, date = wc.parse_worldcode_name(Path(
        "worldcode_ISuit-V3-01350F61_2026-10-28-15-23-14_0_vlta_reorg_sample_1-0"))
    assert sn == "01350F61" and date == "20261028"


def test_left_video_decoder_input():
    # Exercise the adapter through the first decode in both modes.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = root / "datacore_data"
        data.mkdir()
        cameras = []
        for name in wc.PAIRS["left-hand"]:
            cameras.append(dict(name=name, calibration=dict(ImageSize=[1920, 1536])))
            (data / (name + "_960.mp4")).touch()
            (data / (name + "_960.json")).write_text(json.dumps([
                dict(width=960, height=768, frame_timestamps_ns=t)
                for t in (1000000000, 1033333333)]))
        calib = root / "calibration.yaml"
        calib.write_text(yaml.safe_dump(dict(sensors=dict(camera=cameras))))
        args = ["prepare_worldcode", "--worldcode", str(root), "--out", str(root / "out"),
                "--pair", "left-hand", "--calib-yaml", str(calib)]
        remote = args[:-2] + ["--sn", "01350F61", "--date", "20261028"]
        with mock.patch.object(sys, "argv", remote), mock.patch.dict(wc.os.environ, clear=True), \
                mock.patch.object(wc, "fetch_calibration_yaml", side_effect=StopIteration) as fetch:
            with contextlib.redirect_stderr(io.StringIO()) as err, np.testing.assert_raises(SystemExit):
                wc.main()
            assert "WORLDCODE_CALIB_TOKEN" in err.getvalue()
            fetch.assert_not_called()
            wc.os.environ["WORLDCODE_CALIB_TOKEN"] = "test-value"
            with np.testing.assert_raises(StopIteration):
                wc.main()
            fetch.assert_called_once_with("01350F61", "20261028", "test-value")
        for extra in ([], ["--monocular"]):
            with mock.patch.object(sys, "argv", args + extra), \
                    mock.patch.object(wc, "decode_video", side_effect=StopIteration) as decode:
                with np.testing.assert_raises(StopIteration):
                    wc.main()
                assert decode.call_args[0][0] == data / "camera-rtsp-ll-hand_960.mp4"

        # Only the second and fourth cam0 exposures have a stereo partner.
        # Switching from a same-size mono cache must not reuse the old pixels.
        stamps = [1000000000, 1033333333, 1066666666, 1100000000]
        for channel, times in zip(wc.PAIRS["left-hand"], [stamps, stamps[1::2]]):
            (data / (channel + "_960.json")).write_text(json.dumps([
                dict(width=960, height=768, frame_timestamps_ns=t) for t in times]))

        def decode_left(video, target, _filters, count, _temporary):
            assert video == data / "camera-rtsp-ll-hand_960.mp4"
            target.mkdir()
            for i in range(count):
                (target / f"{i:06d}.png").write_bytes(bytes([i]))

        for extra, expected in (([], [0, 1]), (["--paired-timestamps"], [1, 3])):
            options = args + ["--monocular", "--keep-frames", "--max-frames", "2"] + extra
            with mock.patch.object(sys, "argv", options), \
                    mock.patch.object(wc, "decode_video", side_effect=decode_left) as decode, \
                    mock.patch.object(wc, "prepare_masks", side_effect=StopIteration):
                with np.testing.assert_raises(StopIteration):
                    wc.main()
                assert decode.call_count == 1
            out = root / "out"
            assert [(out / "left" / f"{i:06d}.png").read_bytes()[0] for i in range(2)] == expected
            rows = (out / "stereo.csv").read_text().splitlines()[1:]
            assert [int(row.split(",")[0]) for row in rows] == [stamps[i] for i in expected]


def test_distinct_exposure_times():
    # A missing camera image must never let two left exposures share one right image.
    records = lambda *ts: [dict(frame_timestamps_ns=t) for t in ts]
    assert wc.pair_frames_by_timestamp(records(1, 4, 100), records(2, 99),
                                       tolerance_s=5e-9) == [(0, 0), (2, 1)]
    assert wc.pair_frames_by_timestamp(records(1), []) == []
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        stereo = dict(cam0={}, cam1={}, T_body_from_cam1=np.eye(4))
        with mock.patch.object(wc, "write_camera_sensor"):
            wc.write_mav0(out, stereo, [10000000, 20000000], None,
                          SimpleNamespace(monocular=False), np.eye(4),
                          right_timestamps=[11000000, 19500000])
            path = out / "mav0/cam1/capture.csv"
            assert path.read_text().splitlines()[1:] == [
                "10000000,11000000", "20000000,19500000"]
            (out / "mav0/mask0.png").write_bytes(b"stale")
            try:
                wc.write_mav0(out, stereo, [1], None, SimpleNamespace(monocular=True),
                              np.eye(4))
            except ValueError as error:
                assert "mask" in str(error)
            else:
                raise AssertionError("stale mask silently re-enabled")


def test_protect_existing_images():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        raw = out / "mav0/cam0/data"
        raw.mkdir(parents=True)
        original = raw / "frame.png"
        original.write_bytes(b"original pixels")
        with mock.patch.object(wc, "write_camera_sensor"), np.testing.assert_raises(ValueError):
            wc.write_mav0(out, dict(cam0={}), [1], None, SimpleNamespace(monocular=True),
                          np.eye(4))
        assert original.read_bytes() == b"original pixels"


def test_prepared_pair_can_be_moved():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "scratch"
        for folder in ("left", "right"):
            (out / folder).mkdir(parents=True)
            (out / folder / "000000.png").write_bytes(folder.encode())
        stereo = dict(cam0={}, cam1={}, T_body_from_cam1=np.eye(4))
        with mock.patch.object(wc, "write_camera_sensor"):
            wc.write_mav0(out, stereo, [1], None, mock.Mock(monocular=False), np.eye(4))
        target = out.rename(Path(tmp) / "cache")
        for cam, folder in (("cam0", "left"), ("cam1", "right")):
            assert (target / "mav0" / cam / "data/000000.png").read_bytes() == folder.encode()


def test_sparse_upper_camera():
    stamps = [10_000_000, 40_000_000, 70_000_000, 100_000_000]
    upper = [{"frame_timestamps_ns": t} for t in (39_700_000, 70_100_000, 100_000_000)]
    pairs = wc.upper_pairs(stamps, upper)
    assert pairs == [(1, 0), (2, 1), (3, 2)]
    assert wc.upper_pairs([1, 2], [{"frame_timestamps_ns": 1}]) == [(0, 0)]
    try:
        wc.upper_pairs(stamps, upper[::-1])
        raise AssertionError("unordered captures accepted")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        video = root / "upper.mp4"
        video.touch()
        args = SimpleNamespace(out=root, keep_frames=False, no_mask=True, temporary_frames=False)
        source = dict(path=video, frames=upper, width=8, height=6)
        camera = dict(resolution=[8, 6], intrinsics=[2., 2., 4., 3.],
                      distortion=[0.] * 4, T_body_from_cam=np.eye(4))

        def decode(_, path, vf, count, temporary):
            path.mkdir()
            for k in range(count):
                (path / f"{k:06d}.png").write_bytes(bytes([k]))

        with mock.patch.object(wc, "decode_video", side_effect=decode) as decoder:
            for reuse in (False, True):
                args.keep_frames = reuse
                wc.write_upper(args, "upper", source, pairs, stamps, camera, None)
            assert decoder.call_count == 1
        cam = root / "mav0/cam2"
        assert (cam / "data.csv").read_text().splitlines()[1] == "40000000,000001.png"
        assert (cam / "capture.csv").read_text().splitlines()[1] == "40000000,39700000"
        assert (cam / "data/000001.png").read_bytes() == b"\x00"
        assert not (cam / "data/000000.png").exists()


def main():
    test_sparse_upper_camera()
    test_left_video_decoder_input()
    test_distinct_exposure_times()
    test_protect_existing_images()
    test_prepared_pair_can_be_moved()
    test_body_frame_is_imu()
    test_optional_imu_correction()
    test_camera_truth_maps_to_body()
    test_worldcode_name()
    test_rolling_shutter_metadata()
    print("prepare_worldcode adapter checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
