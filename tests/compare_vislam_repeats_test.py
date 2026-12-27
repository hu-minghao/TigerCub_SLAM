"""Strict common-exposure scoring, including the rectified Tbc convention."""
import csv
import json
import os
import subprocess
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import vislam_blackout as blackout
from compare_vislam_repeats import compare, motion_steps, orb_stream, write_scores
from prepare_orbslam3_euroc import (image_stamps, instrument, native_resolution,
                                     rectified_settings, stereo_rig_settings)


def write_rows(path, rows):
    path.write_text("".join(",".join(map(str, row)) + "\n" for row in rows))


with TemporaryDirectory() as temp:
    root = Path(temp)
    tiger = root / "tiger"
    orb = root / "orb"
    for name in ("cam0", "imu0", "state_groundtruth_estimate0", "tiger", "orb"):
        path = root / name
        path.mkdir()
        (path / "sensor.yaml").write_text("T_BS: " + str(np.eye(4).flatten().tolist()))
    t = np.arange(81, dtype=np.int64) * 50_000_000 + 1_400_000_000_000_000_000
    x = np.arange(len(t)) * .05
    xyz = np.c_[x, np.sin(x), np.cos(x)]
    r = Rotation.from_rotvec(np.c_[x * .4, x * .2, x * .1])
    write_rows(root / "cam0/data.csv", ((stamp, f"{stamp}.png") for stamp in t))
    (root / "cam1").mkdir()
    write_rows(root / "cam1/data.csv", ((stamp, f"{stamp}.png") for stamp in t[1:]))
    assert image_stamps(root, False) == list(t)
    assert image_stamps(root, True) == list(t[1:])
    write_rows(root / "cam1/data.csv", ((stamp, f"{stamp}.png") for stamp in t))
    write_rows(root / "state_groundtruth_estimate0/data.csv",
               ([stamp, *p, q[3], *q[:3]] for stamp, p, q in zip(t, xyz, r.as_quat())))
    manifest = dict(
        mode="stereo", completed=True, online_vislam=True, metric_scale=True, inertial_ba=True,
        gravity_aligned=True, frames=len(t))
    (tiger / "run.json").write_text(json.dumps(manifest))
    keys = "tx ty tz qx qy qz qw".split()
    poses = np.c_[xyz, r.as_quat()]
    write_rows(tiger / "trajectory_imu.csv",
               [["timestamp_ns", *keys]] + [[a, *p] for a, p in zip(t, poses)])
    headers = [f"{name}_from_body_{k}" for name in ("odom", "map") for k in keys]
    write_rows(tiger / "online_poses.csv",
               [["timestamp_ns", "session_id", *headers]] +
               [[a, 1 + int(a >= t[40]), *p, *p] for a, p in zip(t, poses)])
    # A complete timestamp-selected mission should not be mistaken for a
    # truncated replay. The logger must prove which exposures were selected.
    selected = root / "sampled"
    selected.mkdir()
    (selected / "run.json").write_text(json.dumps(dict(
        manifest, image_rate_hz=10., frames=len(t[::2]), inertial_ba=False)))
    write_rows(selected / "image_selection.csv",
               [["frame", "source_frame", "timestamp_ns"]] +
               [[i, 2 * i, a] for i, a in enumerate(t[::2])])
    write_rows(selected / "online_poses.csv",
               [["timestamp_ns", "session_id", *headers]] +
               [[a, 1, *p, *p] for a, p in zip(t[::2], poses[::2])])
    assert compare(root, [selected], [])["online"]["samples"] == len(t[::2])
    (selected / "run.json").write_text(json.dumps(dict(
        manifest, image_rate_hz=10., frames=len(t[::2]))))
    try:
        compare(root, [selected, tiger], [])
    except ValueError as error:
        assert "selected camera" in str(error)
    else:
        raise AssertionError("Mixed exposure sets compared without a warning")
    # An independent 10% scale error must survive rigid-body alignment.
    np.savetxt(orb / "f_live.txt", np.c_[t, xyz * 1.1, r.as_quat()])
    tbc = np.eye(4)
    tbc[:3, :3] = Rotation.from_rotvec([0., .15, -.3]).as_matrix()
    tbc[:3, 3] = [.2, .1, .1]
    twb = np.tile(np.eye(4), (len(t), 1, 1))
    twb[:, :3, :3], twb[:, :3, 3] = r.as_matrix(), xyz
    tcw = np.linalg.inv(twb @ tbc)[:, :3, :].reshape(len(t), 12)
    stream = np.c_[t * 1.e-9, tcw]
    np.savetxt(orb / "orb-tcw.txt", np.delete(stream, 20, axis=0))
    result = compare(root, [tiger], [orb], tbc)
    assert result["online"]["samples"] == result["common"]["samples"] == 80
    assert result["online"]["segments"] == 3
    assert result["online"]["summary"]["orb/tracking"]["ate_cm"]["median"] < 1.e-8
    assert result["final"]["segments"] == 1
    assert result["final"]["samples"] == 81
    assert result["final"]["summary"]["orb/final"]["ate_cm"]["median"] > 10.
    assert result["final"]["scores"][0]["pairs_2s"] == 41
    (tiger / "run.json").write_text(json.dumps(dict(manifest, inertial_ba=False)))
    causal = compare(root, [tiger], [orb], tbc)
    assert causal["final"] is None and causal["common"] == causal["online"]
    write_scores(root / "causal.csv", causal)
    assert "/final" not in (root / "causal.csv").read_text()
    # Ordinary GUI runs record the input to the application of the loop
    # correction, even without a second pose graph.
    (tiger / "run.json").write_text(json.dumps(dict(
        manifest, inertial_ba=False, compare_loop_models=False, loop_model="4dof")))
    write_rows(tiger / "metric_loop_raw.csv",
               [["timestamp_ns", *headers[:7]]] +
               [[a, *p] for a, p in zip(t, poses)])
    before = compare(root, [tiger], [orb], tbc, include_pre_loop=True)
    summary = before["online"]["summary"]
    assert summary["tiger/pre_loop"] == summary["tiger/odom"]
    assert "tiger/se3" not in summary
    try:
        compare(root, [tiger], [], include_loop_variants=True)
        raise AssertionError("no alternate graph was evaluated")
    except ValueError as error:
        assert "compare-loop-models" in str(error)
    for model, alternative in [("4dof", "se3"), ("se3", "4dof")]:
        (tiger / "run.json").write_text(json.dumps(dict(
            manifest, inertial_ba=False, compare_loop_models=True, loop_model=model)))
        for suffix in ("raw", "alternative"):
            write_rows(tiger / f"metric_loop_{suffix}.csv",
                       [["timestamp_ns", *headers[:7]]] +
                       [[a, *p] for a, p in zip(t, poses)])
        pair = compare(root, [tiger], [orb], tbc, include_loop_variants=True)
        assert pair["online"]["samples"] == causal["online"]["samples"]
        summary = pair["online"]["summary"]
        assert summary["tiger/pre_loop"] == summary["tiger/odom"]
        assert summary["tiger/" + alternative] == summary["tiger/odom"]
        assert pair["primary_loop_model"] == model
        local = compare(root, [tiger], [], include_loop_variants=True)
        assert local["primary_loop_model"] == model
        assert local["online"]["samples"] >= pair["online"]["samples"]
        assert "orb/tracking" not in local["online"]["summary"]
        assert local["verified_orb_inputs"] == []
        assert local["orb_tracking_source"] is None
        # Mismatched outputs cannot silently discard the bad interval.
        write_rows(tiger / "metric_loop_alternative.csv",
                   [["timestamp_ns", *headers[:7]]] +
                   [[a, *p] for a, p in zip(t[1:], poses[1:])])
        try:
            compare(root, [tiger], [orb], tbc, include_loop_variants=True)
            raise AssertionError("Accepted a missing comparison pose")
        except ValueError as exc:
            assert "loop timestamps" in str(exc)
    (tiger / "run.json").write_text(json.dumps(dict(manifest, frames=len(t) - 1)))
    try:
        compare(root, [tiger], [orb], tbc)
        raise AssertionError("Accepted a completed prefix as a full run")
    except ValueError as error:
        assert "81 input frames" in str(error), error
    (tiger / "run.json").write_text(json.dumps(manifest))
    assert not result["verified_orb_inputs"]
    np.savetxt(orb / "orb-exposures.txt", t[:-1] * 1.e-9)
    try:
        compare(root, [tiger], [orb], tbc)
        raise AssertionError("Accepted a truncated ORB input")
    except ValueError as error:
        assert "81 input frames" in str(error), error
    np.savetxt(orb / "orb-exposures.txt", t * 1.e-9)
    assert compare(root, [tiger], [orb], tbc)["verified_orb_inputs"] == [orb.name]
    # Change time offset in the middle. Insert inter-image IMU packets and
    # drop one between exposures, without losing the exposure at either end.
    offset = np.where(x < 2., -5_000_000, 5_000_000)
    write_rows(tiger / "vislam.csv", [["timestamp_ns", "status", "offset_ns"]] +
               [[a, "tracked", d] for a, d in zip(t, offset)])
    packets = [["timestamp_ns", "segment", "last_update_ns", "px", "py", "pz", *keys[3:]]]
    for i, a in enumerate(t):
        for j in range(10):
            if i == 60 and j == 2:
                continue
            packets.append([a + offset[i] + j * 5_000_000, 1, a,
                            *(poses[i] if j == 0 else poses[0])])
    write_rows(tiger / "imu_odometry.csv", packets)
    scored = compare(root, [tiger], [orb], tbc, include_imu=True)
    assert scored["online"]["summary"]["tiger/imu"]["ate_cm"]["median"] < 1.e-8
    assert scored["online"]["segments"] == 4
    info = scored["continuity"]["tiger"]["imu_packets"]
    assert info["matched"] == 81 and info["median_hz"] == 200.
    assert info["gaps"] == 2 and info["max_match_error_ns"] == 0
    assert info["all_packets"]["samples"] == 798
    assert info["all_packets"]["ate_cm"] > 1.  # non-exposure poses differ
    write_scores(root / "scores.csv", scored)
    with (root / "scores.csv").open() as saved:
        table = list(csv.DictReader(saved))
    assert len(table) == 6 + 2 + 4 + 6 + 1
    assert all(r["input_verified"] == "1" for r in table)
    assert table[-1]["scope"] == "packets" and table[-1]["samples"] == "798"
    assert table[-1]["missing_intervals"] == "2"
    assert table[-1]["peak_step_error_cm"] == ""
    assert float(table[-1]["ate_cm"]) > 1.
    common = [r for r in table if r["scope"] == "common"]
    assert len(common) == 6 and all(r["samples"] == "80" for r in common)
    assert len({r["pairs_2s"] for r in common}) == 1
    assert scored["final"]["segments"] == 1
    # Test outages with an IMU sample missing between two camera times.
    # A perfect match on the exposure grid must not hide a faulty propagator.
    (root / "cam1/sensor.yaml").write_text("calibration")
    for sensor in ("cam0", "cam1"):
        source = root / sensor / "data"
        source.mkdir()
        write_rows(source.parent / "exposure.csv",
                   [[stamp, 0.001 if sensor == "cam0" else 0.002] for stamp in t])
        for stamp in t:
            assert cv2.imwrite(str(source / f"{stamp}.png"), np.ones((8, 12), np.uint8))
    masked = root / "blackout"
    spec = blackout.prepare(root, masked, [60], 3)
    assert not (masked / "state_groundtruth_estimate0").exists()
    assert (masked / "imu0").resolve() == root / "imu0"
    for sensor in ("cam0", "cam1"):
        assert (masked / sensor / "exposure.csv").read_bytes() == (
            root / sensor / "exposure.csv").read_bytes()
        for i in range(59, 64):
            file = Path(sensor) / "data" / f"{t[i]}.png"
            assert cv2.imread(str(root / file)).mean() == 1
            assert cv2.imread(str(masked / file)).mean() == int(i in (59, 63))
    for first in ([0], [80], [5, 8]):
        try:
            blackout.prepare(root, root / "bad", first, 3)
            raise AssertionError("Outage has no clear reference or recovery frame")
        except ValueError:
            assert not (root / "bad").exists()
    write_rows(tiger / "online_odometry.csv", [["timestamp_ns", "observations"]] +
               [[a, 0 if 60 <= i <= 62 else 40] for i, a in enumerate(t)])
    write_rows(tiger / "vislam.csv", [["timestamp_ns", "status", "offset_ns"]] +
               [[a, "imu_bridge" if 60 <= i <= 62 else "fused", d]
                for i, (a, d) in enumerate(zip(t, offset))])
    outage, = blackout.score(root, spec, tiger)["outages"]
    assert outage["blind_updates"] == 3 and outage["visual_observations"] == 0
    assert outage["packet_gaps"] == 1 and outage["segments"] == 1
    assert outage["peak_imu_minus_odom_cm"] == 0 and outage["peak_packet_error_cm"] > 10.
    assert outage["peak_position_error_cm"] < 1.e-8 and outage["recovery_error_cm"] < 1.e-8
    assert outage["recovered"] == "fused" and outage["recovery_observations"] == 40
    # An independently clocked IMU may have no measurement within 1 ms.
    k = next(i for i, row in enumerate(packets[1:], 1) if row[0] == t[61] + offset[61])
    packets[k][0] += 2_000_000
    write_rows(tiger / "imu_odometry.csv", packets)
    try:
        blackout.score(root, spec, tiger)
        raise AssertionError("Synchronous matching accepted a 2 ms offset")
    except ValueError as e:
        assert "unique IMU packet" in str(e)
    shifted, = blackout.score(root, spec, tiger, asynchronous=True)["outages"]
    assert shifted["max_match_ms"] == 2.
    packets[k][0] -= 2_000_000
    packets[31][0] += 2_000_000
    write_rows(tiger / "imu_odometry.csv", packets)
    scored = compare(root, [tiger], [orb], tbc, include_imu=True)
    assert scored["online"]["samples"] == 79
    assert scored["continuity"]["tiger"]["imu_packets"]["matched"] == 80
    # Independent TUM VI sampling. Keep the 2 ms offset inside a healthy
    # bracket, but do not interpolate or take RPE pairs across a truth gap.
    coverage = root / "state_groundtruth_estimate0/coverage.csv"
    write_rows(coverage, [["start_ns", "end_ns"], [t[0], t[30]], [t[42], t[-1]]])
    asynchronous = compare(root, [tiger], [orb], tbc, include_imu=True, tum_vi=True)
    info = asynchronous["continuity"]["tiger"]["imu_packets"]
    assert info["matched"] == 81 and info["max_match_error_ns"] == 2_000_000
    assert info["packet_rpe_tolerance_ns"] == 3_500_000
    assert asynchronous["truth_exposures"] == 70
    assert asynchronous["final"]["segments"] == 2
    assert asynchronous["final"]["scores"][0]["pairs_2s"] == 0
    assert info["all_packets"]["pairs_2s"] == 0
    # A missing IMU sample would put that same association across a gap.
    write_rows(tiger / "imu_odometry.csv", packets[:30] + packets[31:])
    with_gap = compare(root, [tiger], [orb], tbc, include_imu=True, tum_vi=True)
    assert with_gap["continuity"]["tiger"]["imu_packets"]["matched"] == 80
    coverage.unlink()
    write_rows(tiger / "imu_odometry.csv", packets)
    # A direct body export uses the internal rectified extrinsic. Applying
    # the raw cam0 transform again, or mixing up a frame, must not pass.
    body = np.delete(np.c_[t * 1.e-9, poses], 20, axis=0)
    np.savetxt(orb / "orb-twb.txt", body)
    direct = compare(root, [tiger], [orb])
    assert direct["orb_tracking_source"] == "orb-twb.txt"
    assert direct["common"]["summary"]["orb/tracking"]["ate_cm"]["median"] < 1.e-8
    assert 0. < direct["native"][0]["peak_step_cm"] < 10.
    try:
        orb_stream(orb, root, tbc)
        raise AssertionError("Applied camera extrinsics twice")
    except ValueError as error:
        assert "already available" in str(error), error
    for col, message in ((0, "timestamps"), (2, "Inconsistent"), (6, "Inconsistent")):
        wrong = body.copy()
        wrong[-10, col] += .01
        np.savetxt(orb / "orb-twb.txt", wrong)
        try:
            orb_stream(orb, root, None)
            raise AssertionError("Accepted inconsistent tracker exports")
        except ValueError as error:
            assert message in str(error), error
    (orb / "orb-twb.txt").unlink()
    stream[10, 0] += .004
    np.savetxt(orb / "orb-tcw.txt", stream)
    try:
        compare(root, [tiger], [orb], tbc)
        raise AssertionError("Accepted a 4 ms exposure mismatch")
    except ValueError as error:
        assert "1 ms" in str(error), error

# A real sensor gap and a segment change do not count as a correction.
stamps = np.array([0, 5, 10, 15, 55, 60]) * 1_000_000
xyz = np.zeros((6, 3))
xyz[:, 0] = [0., .005, .11, .115, 5., 6.]
check = motion_steps(stamps, xyz, np.tile([1., 0., 0.], (6, 1)),
                     np.array([True, True, True, True, False]))
assert abs(check["peak_cm"] - 10.) < 1.e-9 and check["over_5cm"] == 1
assert check["peak_end_ns"] == 10_000_000 and check["intervals"] == 3

# Keep native timestamps, shutdown and the post-BA export. Only metric
# tracker successes are eligible in the primary comparison.
for stereo in (False, True):
    mode = "IMU_STEREO" if stereo else "IMU_MONOCULAR"
    call = ("SLAM.TrackStereo(imLeftRect,imRightRect,tframe,vImuMeas);" if stereo
            else "SLAM.TrackMonocular(im,tframe,vImuMeas);")
    loop = "while(vTimestampsImu[seq][first_imu[seq]]<=t) first_imu[seq]++;"
    source = ("int main(){ " + loop + " first_imu[seq]--; " + loop +
              " System SLAM(settings, " + mode + ", true); " + call +
              " sleep(); SLAM.Shutdown(); SLAM.SaveTrajectoryEuRoC(output); }")
    code = instrument(source, stereo, threads=1)
    assert "if (first_imu[seq] > 0) first_imu[seq]--;" in code
    assert code.count("while(first_imu[seq] < nImu[seq] && ") == 2
    assert "cv::setNumThreads(1)" in code and code.count(call) == 1
    assert 'std::ofstream processed("orb-exposures.txt")' in code
    assert code.index(call) < code.index("processed <<") < code.index("if (!tcw.empty()")
    assert mode + ", false" in code and "SLAM.GetTimeFromIMUInit() > 0." in code
    assert "sleep(); SLAM.Shutdown(); SLAM.SaveTrajectoryEuRoC" in code
    assert "GetTimeFromIMUInit" not in instrument(source, stereo, include_startup=True)
    v1 = source
    if stereo:
        v1 = v1.replace("imLeftRect,imRightRect", "imLeft,imRight")
        v1 = v1.replace(mode + ", true", mode + ", false")
    sop = instrument(v1, stereo, v1_ros=True)
    raw = v1.replace(mode + ", false", mode + ", true")
    assert instrument(raw, stereo, v1_ros=True, tum_vi=True) == sop
    assert "tcw.empty()" not in sop and "tcw.matrix()" in sop
    assert sop.count("SLAM.GetImuTwb()") == 1 and "orb-twb.txt" in sop
    assert "GetTimeFromIMUInit" not in sop and "SLAM.mpAtlas->isImuInitialized()" in sop
    assert "mpAtlas" not in instrument(v1, stereo, include_startup=True, v1_ros=True)
    assert "GetTrackingState() == 2" in sop and mode + ", false" in sop
    assert sop.index("processed <<") < sop.index("GetImuTwb()") < sop.index("SLAM.Shutdown()")
    try:
        instrument(code, stereo)
        raise AssertionError("Reinstrumented a modified example")
    except ValueError:
        pass


def matrix(name, a):
    data = ", ".join(str(x) for x in a.ravel())
    return (f"{name}: !!opencv-matrix\n   rows: {len(a)}\n   cols: {len(a)}\n"
            f"   dt: d\n   data: [ {data} ]\n")


bc = tbc
left = Rotation.from_rotvec([.04, -.1, 0.]).as_matrix()
right = Rotation.from_rotvec([.01, 0., .01]).as_matrix()
text = "%YAML:1.0\n" + matrix("Tbc", bc) + matrix("LEFT.R", left) + matrix("RIGHT.R", right)
for accepted in (True, False):
    fit = dict(accepted=accepted, pitch_rad=-.004)
    fixed = rectified_settings(text, fit)
    config = cv2.FileStorage(fixed, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    out = config.getNode("Tbc").mat()
    assert np.allclose(out[:3, :3], bc[:3, :3] @ left.T)
    assert np.allclose(out[:, 3], bc[:, 3])
    rot = Rotation.from_rotvec([-.004, 0., 0.]).as_matrix() if accepted else np.eye(3)
    assert np.allclose(config.getNode("RIGHT.R").mat(), rot @ right)
    config.release()

# V1 rectifies inside the system. Pitch rotates the physical right camera
# about the baseline and must leave the left IMU extrinsic unchanged.
lr = np.eye(4)
lr[:3, :3] = left.T @ right
lr[:3, 3] = .11 * left[0]
text = "%YAML:1.0\n" + matrix("Stereo.T_c1_c2", lr) + matrix("IMU.T_b_c1", bc)
assert stereo_rig_settings(text, {"accepted": False}) == text
fixed = stereo_rig_settings(text, {"accepted": True, "pitch_rad": -.004})
config = cv2.FileStorage(fixed, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
updated = config.getNode("Stereo.T_c1_c2").mat()
assert np.allclose(config.getNode("IMU.T_b_c1").mat(), bc)
config.release()
rx = Rotation.from_rotvec([-.004, 0., 0.]).as_matrix()
assert np.allclose(left @ updated[:3, :3], rx @ right)
assert np.allclose(updated[:, 3], lr[:, 3])


# Do not modify the calibrated input size or override any intrinsics.
dimensions = "Camera.width: 752\nCamera.height: 480\n"
assert native_resolution(dimensions + "Camera.newWidth: 600\nCamera.newHeight: 350") == dimensions
assert native_resolution(text) == text

# Check argument forwarding and repeat isolation without a dataset or SLAM build.
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    runner = Path(__file__).resolve().parents[1] / "scripts/run_vislam_accuracy.sh"
    program = root / "print arguments"
    program.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    program.chmod(0o755)
    env = dict(os.environ, TIGER_VSLAM_BIN=str(program))
    data, out = root / "input data", root / "my repeats"
    args = [runner, "--monocular", "--repeat", "2", data, out]
    subprocess.run(args, check=True, env=env, capture_output=True)
    assert "mono_fast_init: true" in (out / "settings.yaml").read_text()
    for index in (1, 2):
        run = out / f"run-{index}"
        cmd = (run / "console.log").read_text().splitlines()
        assert cmd[cmd.index("--output") + 1] == str(run)
        assert cmd[cmd.index("--config") + 1] == str(out / "settings.yaml")
        assert cmd[cmd.index("--euroc-dir") + 1] == str(data)
        assert "--monocular" in cmd and "--offline-imu" not in cmd and "multiview" in cmd
        assert cmd[cmd.index("--history-mode") + 1] == "async"
        assert cmd[cmd.index("--loop-model") + 1] == "auto"
        assert "real " in (run / "timing.txt").read_text()
    assert subprocess.run(args, env=env, capture_output=True).returncode != 0
    check_args = [runner, "--monocular", "--gui", "--check-config"]
    check_out = root / "no output"
    cmd = subprocess.check_output([*check_args, data, check_out], env=env, text=True).splitlines()
    assert "--check-config" in cmd and "--gui" in cmd and "--autoplay" in cmd
    assert cmd[cmd.index("--history-mode") + 1] == "async"
    assert cmd[cmd.index("--backend-threads") + 1] == "1"
    assert cmd[cmd.index("--cv-threads") + 1] == "1"
    assert "--offline-imu" not in cmd
    assert cmd[cmd.index("--imu-solver") + 1] == "multiview"
    assert cmd[cmd.index("--config") + 1].endswith("vislam-accuracy-mono.yaml")
    # Live mono with CPU images avoids the first ORB driver's cold start.
    # Leave stereo, synchronous processing and explicit runtime choices alone.
    runtime_probe = root / "print runtime"
    runtime_probe.write_text('#!/bin/bash\necho "${OPENCV_OPENCL_RUNTIME-unset}"\n')
    runtime_probe.chmod(0o755)
    probe_env = dict(env, TIGER_VSLAM_BIN=str(runtime_probe))
    probe_env.pop("OPENCV_OPENCL_RUNTIME", None)
    probe_env.pop("OPENCV_OPENCL_DEVICE", None)
    for profile in ([], ["--worldcode"]):
        for flags, expected in ((["--monocular"], "disabled"), ([], "unset"), (["--stereo"], "unset"),
                                (["--monocular", "--history-mode", "sync"], "unset"),
                                (["--monocular", "--no-realtime-priority"], "unset"),
                                (["--monocular", "--offline-imu", "--history-mode", "async"], "unset")):
            probe = [runner, "--check-config", *profile, *flags, data, check_out]
            assert subprocess.check_output(probe, env=probe_env, text=True).strip() == expected, probe
    for profile in ("--vehicle-vi", "--kitti00-vislam", "--kitti00-vio"):
        # These profiles set --no-realtime-priority in their feature budgets.
        probe = [runner, "--check-config", profile, data, check_out]
        assert subprocess.check_output(probe, env=probe_env, text=True).strip() == "unset", probe
    probe_env["OPENCV_OPENCL_RUNTIME"] = "explicit-runtime"
    assert subprocess.check_output([*check_args, "--worldcode", data, check_out],
                                   env=probe_env, text=True).strip() == "explicit-runtime"
    invalid = subprocess.run([*check_args, "--repeat", "2", data, check_out],
                             env=env, capture_output=True)
    assert invalid.returncode == 2 and not check_out.exists()
    full_budget = subprocess.check_output(
        [runner, "--monocular", "--offline-imu", "--worldcode", "--rolling-shutter",
         "--no-realtime-priority", data, check_out], env=env, text=True).splitlines()
    assert "--no-realtime-priority" in full_budget and "--features" not in full_budget
    assert "--monocular" in full_budget and "--rolling-shutter" in full_budget
    for solver in ("sparse", "staged"):
        options = ["--worldcode", "--offline-imu", "--imu-solver", solver,
                   "--global-iterations", "25", "--imu-offset-s", "-0.012",
                   "--rs-row-delay-us", "38.04", "--no-track-ray-check"]
        cmd = subprocess.check_output([runner, *options, data, check_out],
                                      env=env, text=True).splitlines()
        assert cmd[cmd.index("--config") + 1].endswith("vislam-worldcode-fisheye.yaml")
        assert "--imu" in cmd and "--no-track-ray-check" in cmd
        for key in ("--imu-solver", "--global-iterations", "--imu-offset-s",
                    "--rs-row-delay-us"):
            assert cmd.count(key) == 1
            assert cmd[cmd.index(key) + 1] == options[options.index(key) + 1]
    for options in (["--online-only", "--imu-solver", "sparse"],
                    ["--imu-solver", "typo"], ["--global-iterations", "0"]):
        invalid = subprocess.run([runner, *options, data, check_out],
                                 env=env, capture_output=True)
        assert invalid.returncode == 2
    args = [runner, "--online-only", data, root / "single"]
    cmd = subprocess.check_output(args, env=env, text=True).splitlines()
    assert "--stereo-cycle" in cmd and "--imu" not in cmd and "--imu-solver" not in cmd
    assert cmd[cmd.index("--config") + 1].endswith("vislam-accuracy-stereo.yaml")
    assert cmd[cmd.index("--backend-threads") + 1] == "1"
    assert cmd[cmd.index("--cv-threads") + 1] == "1"
    assert cmd[cmd.index("--local-ba-max-points") + 1] == "200"
    assert cmd[cmd.index("--local-ba-max-observations") + 1] == "1650"
    assert "--tracking-max-observations" not in cmd
    cmd = subprocess.check_output(
        [runner, "--offline-imu", "--loop-model", "se3", "--compare-loop-models",
         data, root / "offline"], env=env, text=True).splitlines()
    assert "--offline-imu" in cmd and "--compare-loop-models" in cmd
    assert cmd[cmd.index("--loop-model") + 1] == "se3"
    assert cmd[cmd.index("--history-mode") + 1] == "sync"
    assert "--local-ba-max-points" not in cmd
    cmd = subprocess.check_output(
        [runner, "--gui", "--exit-on-finish", "--history-mode", "sync",
         data, root / "display"], env=env, text=True).splitlines()
    assert "--exit-on-finish" in cmd and cmd[cmd.index("--history-mode") + 1] == "sync"
    for bad in (["--exit-on-finish"], ["--gui", "--offline-imu"],
                ["--loop-model", "off", "--compare-loop-models"],
                ["--loop-model", "sim3"], ["--history-mode", "bad"]):
        assert subprocess.run([runner, *bad, data, check_out],
                              env=env, capture_output=True).returncode == 2
    for side, model in [(1, "kb4"), (0, "equidistant")]:
        sensor = data / f"cam{side}" / "sensor.yaml"
        sensor.parent.mkdir(parents=True)
        sensor.write_text(f"camera_model: pinhole\n  distortion_model: {model}  # test\n")
        cmd = subprocess.check_output(args, env=env, text=True).splitlines()
        assert cmd[cmd.index("--config") + 1].endswith("vislam-accuracy-fisheye.yaml")
        assert cmd[cmd.index("--local-ba-max-points") + 1] == "180"
        assert cmd[cmd.index("--local-ba-max-observations") + 1] == "1450"
        assert "--tracking-max-observations" not in cmd
        offline = subprocess.check_output([runner, "--offline-imu", data, root / "offline"],
                                          env=env, text=True).splitlines()
        assert "--local-ba-max-points" not in offline
        cmd = subprocess.check_output([runner, "--monocular", data, root / "mono"],
                                      env=env, text=True).splitlines()
        preset = "vislam-accuracy-mono.yaml" if side == 1 else "vislam-accuracy-fisheye-mono.yaml"
        assert cmd[cmd.index("--config") + 1].endswith(preset)
        assert "--local-ba-max-points" not in cmd
        threads = "2" if side == 0 else "1"
        assert cmd[cmd.index("--backend-threads") + 1] == threads
        assert cmd[cmd.index("--cv-threads") + 1] == threads
        sync = subprocess.check_output(
            [runner, "--monocular", "--offline-imu", data, root / "offline-mono"],
            env=env, text=True).splitlines()
        assert sync[sync.index("--backend-threads") + 1] == "1"
        assert sync[sync.index("--cv-threads") + 1] == "1"
        sensor.unlink()

    # Rebuilding headless alone must not hide a stale GUI parser.
    local_runner = root / "scripts" / runner.name
    local_runner.parent.mkdir()
    local_runner.write_bytes(runner.read_bytes())
    local_runner.chmod(0o755)
    (root / "config").symlink_to(runner.parents[1] / "config")
    parser = root / "src/pipeline/stereo_pipeline_config.cpp"
    parser.parent.mkdir(parents=True)
    parser.touch()
    os.utime(parser, (200, 200))
    for build, stamp in (("build", 100), ("build-headless", 300)):
        binary = root / build / "extras/tiger_vslam"
        binary.parent.mkdir(parents=True)
        binary.write_text('#!/bin/bash\nprintf "%s\\n" "$0" "$@"\n')
        binary.chmod(0o755)
        os.utime(binary, (stamp, stamp))
    env.pop("TIGER_VSLAM_BIN")
    for build, flag in (("build", "--gui"), ("build-headless", "--no-gui")):
        args = [local_runner, "--monocular"]
        if flag == "--gui":
            args.append(flag)
        result = subprocess.run([*args, data, root / "check"], env=env, check=True,
                                capture_output=True, text=True)
        cmd = result.stdout.splitlines()
        assert cmd[0] == str(root / build / "extras/tiger_vslam") and flag in cmd
        assert cmd[cmd.index("--config") + 1].endswith("vislam-accuracy-mono.yaml")
        if flag == "--gui":
            assert f"cmake --build {root / build} --target tiger_vslam" in result.stderr
        else:
            assert not result.stderr
