#!/usr/bin/env python3
"""Compare EuRoC, TUM VI and KITTI runs on shared body exposures with fixed scale."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import compare_mono_vio as vio
import evaluate_euroc as euroc
from prepare_orbslam3_euroc import image_stamps


def summarize(rows):
    """Report each distribution separately. Never select a run on its ATE."""
    keys = ("ate_cm", "rpe_2s_cm", "rpe_2s_deg", "rpe_10s_cm", "rpe_10s_deg")
    summary = {}
    for label in sorted({r["method"] for r in rows}):
        runs = [r for r in rows if r["method"] == label]
        group = summary[label] = {"runs": len(runs)}
        for key in keys:
            if not all(key in run for run in runs):
                continue
            values = [run[key] for run in runs]
            group[key] = dict(best=min(values), median=float(np.median(values)),
                              worst=max(values))
    return summary


def group_score(camera, gt, rotations, reference, streams, cuts, tolerance_ns=1_000_000):
    # Intersect all repeats before alignment. No frame, pose, or RPE pair is
    # rejected on the basis of its error. The native score exposes lost spans.
    times = camera
    for _, _, stamps, _ in streams:
        times = np.intersect1d(times, stamps, assume_unique=True)
    if len(times) < 3:
        raise ValueError("Insufficient shared exposures with ground truth")
    columns = np.searchsorted(camera, times)
    segments = vio.comparison_segments(times, reference[columns], cuts)
    scores = []
    for method, name, stamps, poses in streams:
        selected = poses[np.searchsorted(stamps, times)]
        result = vio.score(times, selected, gt[columns], rotations[columns], segments,
                           tolerance_ns=tolerance_ns)
        scores.append(dict(method=method, run=name, **result))
    return dict(samples=len(times), start_ns=int(times[0]), end_ns=int(times[-1]),
                segments=int(segments[-1]) + 1, summary=summarize(scores), scores=scores)


def motion_steps(stamps, positions, velocity, allowed):
    """Compare position increments with integrated velocity. Never gate scoring on this."""
    step = np.diff(positions, axis=0)
    dt = np.diff(stamps) * 1.e-9
    travel = .5 * dt[:, None] * (velocity[1:] + velocity[:-1])
    use = np.flatnonzero(allowed & (dt > 0.) & (dt <= .020001))
    if not len(use):
        return {}
    errors = 100. * np.linalg.norm((step - travel)[use], axis=1)
    peak = int(np.argmax(errors))
    return dict(intervals=len(use), peak_cm=float(errors[peak]),
                peak_end_ns=int(stamps[use[peak] + 1]), over_5cm=int((errors > 5.).sum()),
                p99_cm=float(np.percentile(errors, 99.)))


def reference_check(dataset):
    with (dataset / "state_groundtruth_estimate0/data.csv").open() as stream:
        rows = [r for r in csv.reader(stream) if r and not r[0].startswith("#")]
    if not rows or any(len(r) < 11 for r in rows):
        return {}
    stamps = np.array([int(r[0]) for r in rows], dtype=np.int64)
    position = np.array([r[1:4] for r in rows], dtype=float)
    velocity = np.array([r[8:11] for r in rows], dtype=float)
    ref = euroc.reference_segments(dataset, stamps)
    return motion_steps(stamps, position, velocity, (ref[1:] >= 0) & (np.diff(ref) == 0))


def imu_exposures(root, camera, dataset, asynchronous=False, *, kitti=False):
    """Sample actual published IMU packets, never predictions reconstructed from poses."""
    with (root / "vislam.csv").open() as stream:
        offsets = {int(row["timestamp_ns"]): int(row["offset_ns"])
                   for row in csv.DictReader(stream)}
    exposures = np.array([t for t in camera if t in offsets], dtype=np.int64)
    query = exposures + np.array([offsets[t] for t in exposures], dtype=np.int64)
    if np.any(np.diff(query) <= 0):
        raise ValueError("Time calibration reversed the exposure order")
    keys = ("px", "py", "pz", "qx", "qy", "qz", "qw")
    with (root / "imu_odometry.csv").open() as stream:
        records = csv.DictReader(stream)
        speed = ("vx", "vy", "vz")
        has_speed = set(speed).issubset(records.fieldnames or [])
        packets = [(int(row["timestamp_ns"]), int(row["segment"]),
                    [float(row[k]) for k in keys],
                    [float(row[k]) for k in speed] if has_speed else []) for row in records]
    stamps = np.array([p[0] for p in packets], dtype=np.int64)
    interval = np.diff(stamps)
    if not len(interval) or np.any(interval <= 0):
        raise ValueError("Expected increasing IMU packet timestamps")
    poses = np.array([p[2] for p in packets])
    if (not np.isfinite(poses).all() or
            not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1., atol=1e-3)):
        raise ValueError("Invalid IMU packet pose")
    gap = interval > 1.5 * np.median(interval)
    cuts = gap | (np.diff([p[1] for p in packets]) != 0)
    index, error, valid = vio.nearest_packets(stamps, query, cuts, asynchronous)
    tolerance_ns = 1_000_000
    if asynchronous:
        # 399 TUM VI intervals span ~2.0012 s and 398 span ~1.9962 s.
        # A strict 1 ms tolerance would leave zero 2 s packet pairs.
        tolerance_ns = int(np.ceil(.5 * np.max(interval[~gap])))
    if valid.sum() < 3 or np.any(np.diff(index[valid]) <= 0):
        raise ValueError("Expected distinct IMU packets near camera + offset")
    # Even sub-frame interruptions split RPE. Convert back to the camera
    # clock using the offset at each exposure, including time calibration.
    epoch = np.searchsorted(stamps[1:][cuts], stamps[index[valid]], side="right")
    times = exposures[valid]
    boundaries = set(map(int, times[1:][np.diff(epoch) != 0]))
    info = dict(packets=len(packets), matched=len(times), gaps=int(gap.sum()),
                median_hz=1.e9 / float(np.median(interval)),
                max_interval_ms=float(interval.max()) * 1.e-6,
                max_match_error_ns=int(error[valid].max()),
                packet_rpe_tolerance_ns=tolerance_ns)
    if has_speed:
        velocity = np.array([p[3] for p in packets])
        if not np.isfinite(velocity).all():
            raise ValueError("Invalid IMU packet velocity")
        info["motion"] = motion_steps(stamps, poses[:, :3], velocity, ~cuts)
    # Also expose packets between camera samples. A single rigid alignment
    # includes any reset jump. Only relative pairs stop at a discontinuity.
    if kitti:
        # KITTI reference poses are at cam0 exposure times. Evaluate raw
        # packets on that clock, even with a non-zero camera-to-OXTS delay.
        # Interpolate the delay only. No packet or pose is synthesized.
        delays = np.interp(stamps - query[0], query - query[0], query - exposures)
        stamps = stamps - np.rint(delays).astype(np.int64)
        info["reference_clock"] = "cam0"
    mask, xyz, rot = euroc.read_truth(dataset, stamps, body=True)
    if mask.sum() >= 3:
        reference = euroc.reference_segments(dataset, stamps[mask])
        parts = vio.comparison_segments(stamps[mask], reference,
                                        set(map(int, stamps[1:][cuts])))
        info["all_packets"] = dict(samples=int(mask.sum()),
                                   **vio.score(stamps[mask], poses[mask], xyz, rot, parts,
                                               tolerance_ns=tolerance_ns))
    return (times, poses[index[valid]]), boundaries, info


def orb_stream(root, dataset, tbc):
    """The Sophus adapter logs both pose conventions at each tracking success."""
    body = root / "orb-twb.txt"
    if not body.exists():
        return vio.orb_tracking(root / "orb-tcw.txt", dataset, tbc)
    if tbc is not None:
        raise ValueError("Body poses already available. Omit --orb-config for --v1-ros.")
    stamps, wb = vio.body_tum(body)
    camera, wc = vio.orb_tracking(root / "orb-tcw.txt", dataset, np.eye(4))
    if not len(stamps) or not np.array_equal(stamps, camera):
        raise ValueError(f"Unpaired ORB body and camera timestamps in {root}")
    # The two files use different directions. T_BC = inv(T_WB) * inv(T_CW)
    # must be rigid even during a change of map frame or IMU initialization.
    bw = Rotation.from_quat(wb[:, 3:]).inv()
    translation = bw.apply(wc[:, :3] - wb[:, :3])
    rotation = euroc.matrix(bw * Rotation.from_quat(wc[:, 3:]))
    if (np.linalg.norm(translation - translation[0], axis=1).max() > 1.e-3 or
            np.linalg.norm(rotation - rotation[0], axis=(1, 2)).max() > 1.e-3):
        raise ValueError(f"Inconsistent ORB body and camera poses in {root}")
    return stamps, wb


def global_stream(root, stamps):
    summary = json.loads((root / "gnss_summary.json").read_text())
    with (root / "global_poses.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    times = np.array([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
    if (summary["mode"] not in ("fix", "raw") or not summary["aligned"] or
            not len(times) or len(times) != summary["poses"] or
            not np.array_equal(stamps[-len(times):], times) or
            any(int(row["last_gnss_ns"]) > t for t, row in zip(times, rows))):
        raise ValueError(f"Unaligned, incomplete or noncausal GNSS trajectory in {root}")
    keys = ("east_m", "north_m", "up_m", "qx", "qy", "qz", "qw")
    poses = np.array([[float(row[k]) for k in keys] for row in rows])
    return summary, (times, poses)


def compare(dataset, tiger, orb, orb_tbc=None, vins=None, include_imu=False, tum_vi=False,
            include_loop_variants=False, include_pre_loop=False, kitti=False,
            include_gnss=False, gnss_replay=None):
    if gnss_replay is not None and len(tiger) != 1:
        raise ValueError("--gnss-replay requires one matching Tiger VIO run")
    for sensor in ("imu0", "state_groundtruth_estimate0"):
        if not np.allclose(euroc.read_calibration(dataset / sensor / "sensor.yaml"),
                           np.eye(4), atol=1e-8, rtol=0):
            raise ValueError(f"Expected body-frame {sensor}")
    if not tiger:
        raise ValueError("Expected at least one Tiger run")
    if not orb and orb_tbc is not None:
        raise ValueError("--orb-config requires --orb")
    for roots in (tiger, orb):
        if len({root.resolve() for root in roots}) != len(roots):
            raise ValueError("Repeated run directory")
        if len({root.name for root in roots}) != len(roots):
            raise ValueError("Give each repeat a distinct directory name")
    manifests = [json.loads((root / "run.json").read_text()) for root in tiger]
    primary = manifests[0].get("loop_model")
    if any(m.get("loop_model") != primary for m in manifests):
        primary = None
    if include_loop_variants and (primary not in ("4dof", "se3") or
                                  not all(m.get("compare_loop_models") for m in manifests)):
        raise ValueError("Use --compare-loop-models and one primary model for every run")
    mode = manifests[0]["mode"]
    if mode not in ("monocular", "stereo") or any(m["mode"] != mode for m in manifests):
        raise ValueError("Compare monocular and stereo in separate invocations")
    # The online-only exporter can still write trajectory_imu.csv from the
    # local map at its *last* scale. It is not an inertial batch solution.
    batches = [m.get("inertial_ba") for m in manifests]
    if any(type(v) is not bool for v in batches) or len(set(batches)) != 1:
        raise ValueError("Use a consistent inertial_ba flag for all repeats")
    terminal = batches[0]
    # A --max-frames run can also finish successfully. Only the full input
    # is eligible, even when tracking starts late or loses many exposures.
    if kitti and tum_vi:
        raise ValueError("Choose either --kitti or --tum-vi")
    camera = (euroc.read_camera_times(dataset) if kitti else
              np.asarray(image_stamps(dataset, mode == "stereo"), dtype=np.int64))
    if len(camera) < 3 or np.any(np.diff(camera) <= 0):
        raise ValueError("Invalid cam0 timeline")
    if kitti and mode == "stereo" and not np.array_equal(
            camera, euroc.read_camera_times(dataset, "cam1")):
        raise ValueError("KITTI cam0 and cam1 exposure timestamps differ")
    selected = [euroc.selected_camera_times(camera, root, manifest)
                for root, manifest in zip(tiger, manifests)]
    if any(not np.array_equal(stamps, selected[0]) for stamps in selected[1:]):
        raise ValueError("Repeated runs must use the same selected camera exposures")
    camera = selected[0]
    if len(camera) < 3:
        raise ValueError("Insufficient selected exposures")
    # KITTI's observed camera period is about 103.6 ms. Use the nearest
    # actual exposure within half a period, keeping 1 ms for EuRoC and TUM.
    tolerance = int(np.ceil(np.median(np.diff(camera)) / 2)) if kitti else 1_000_000
    mask, gt, rotations = euroc.read_truth(dataset, camera, body=True)
    truth = camera[mask]
    reference = euroc.reference_segments(dataset, truth)
    native, continuity = [], {}
    online, final = [], []
    online_cuts, final_cuts = set(), set()

    def add(group, method, name, stream, boundaries=()):
        stamps, poses = vio.canonical(*stream, camera)
        # Independent cameras can miss an exposure. Never pair across a gap
        # in tracking or a known segment boundary, even for a faster stream.
        period = int(np.median(np.diff(stamps)))
        gaps = stamps[1:][np.diff(stamps) > 1.5 * period]
        breaks = set(boundaries).union(map(int, gaps))
        (online_cuts if group is online else final_cuts).update(breaks)
        record = (method, name, stamps, poses)
        group.append(record)
        result = group_score(truth, gt, rotations, reference, [record], breaks, tolerance)
        # The largest consecutive displacement can expose changes of map
        # frame in a tracking API. It never filters a pose from ATE or RPE.
        step = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1)
        peak = int(np.argmax(np.where(np.diff(stamps) <= 1.5 * period, step, -1.)))
        native.append(dict(samples=result["samples"], output=len(stamps),
                           peak_step_cm=float(step[peak]) * 100.,
                           peak_step_at_s=float(stamps[peak + 1] - camera[0]) * 1.e-9,
                           first_output_s=float(stamps[0] - camera[0]) * 1.e-9,
                           missing_intervals=len(gaps),
                           max_interval_s=float(np.diff(stamps).max()) * 1.e-9,
                           **result["scores"][0]))

    for root, manifest in zip(tiger, manifests):
        if not (manifest["completed"] and manifest["online_vislam"] and
                manifest["metric_scale"] and manifest["gravity_aligned"]):
            raise ValueError(f"Unfinished or nonmetric run in {root}")
        if manifest.get("frames") != len(camera):
            raise ValueError(f"Expected all {len(camera)} input frames in {root}, "
                             f"got {manifest.get('frames')}")
        breaks, continuity[root.name] = vio.run_continuity(root, camera_clock=kitti)
        odom = vio.body_csv(root / "online_poses.csv", "odom_from_body_")
        add(online, "tiger/odom", root.name, odom, breaks)
        add(online, "tiger/map", root.name,
            vio.body_csv(root / "online_poses.csv", "map_from_body_"), breaks)
        if include_gnss or gnss_replay is not None:
            gnss, stream = global_stream(gnss_replay or root, odom[0])
            if gnss_replay is None and manifest.get("gnss_mode", gnss["mode"]) != gnss["mode"]:
                raise ValueError(f"GNSS mode mismatch in {root}")
            continuity[root.name]["gnss"] = gnss
            add(online, "tiger/gnss-" + gnss["mode"], root.name, stream, breaks)
        if include_pre_loop or include_loop_variants:
            variants = [("raw", "pre_loop")]
            if include_loop_variants:
                variants.append(("alternative", "se3" if primary == "4dof" else "4dof"))
            for suffix, method in variants:
                stream = vio.body_csv(root / f"metric_loop_{suffix}.csv", "odom_from_body_")
                if not np.array_equal(odom[0], stream[0]):
                    raise ValueError(f"Mismatched loop timestamps for {method} in {root}")
                add(online, "tiger/" + method, root.name, stream, breaks)
        if include_imu:
            stream, cuts, info = imu_exposures(root, camera, dataset, tum_vi or kitti, kitti=kitti)
            continuity[root.name]["imu_packets"] = info
            add(online, "tiger/imu", root.name, stream, breaks | cuts)
        if terminal:
            add(final, "tiger/final", root.name, vio.body_csv(root / "trajectory_imu.csv"))
    # Record the returned Track* calls even when tracking is lost. Older
    # exports can still be scored, with input coverage explicitly unknown.
    has_body = [(root / "orb-twb.txt").exists() for root in orb]
    if any(has_body) and not all(has_body):
        raise ValueError("Compare different ORB tracking adapters in separate invocations")
    verified = []
    for root in orb:
        recorded = root / "orb-exposures.txt"
        if recorded.exists():
            stamps = np.loadtxt(recorded, ndmin=1)
            if (stamps.shape != camera.shape or not np.isfinite(stamps).all() or
                    np.any(abs(stamps * 1.e9 - camera) > 1000)):
                raise ValueError(f"Expected all {len(camera)} input frames in {root}")
            verified.append(root.name)
        add(online, "orb/tracking", root.name,
            orb_stream(root, dataset, orb_tbc))
        if terminal:
            add(final, "orb/final", root.name, vio.orb_final(root / "f_live.txt"))
    if vins:
        add(online, "vins/online", vins.name, vio.body_tum(vins))
    return dict(mode=mode, frame="body", alignment="SE3", clock="cam0",
                camera_rpe_tolerance_ns=tolerance,
                primary_loop_model=primary,
                exposures=len(camera), truth_exposures=len(truth),
                verified_orb_inputs=verified,
                orb_tracking_source=(None if not orb else
                                     "orb-twb.txt" if all(has_body) else "orb-tcw.txt"),
                reference_motion=reference_check(dataset), continuity=continuity, native=native,
                common=group_score(truth, gt, rotations, reference, online + final,
                                   online_cuts | final_cuts, tolerance),
                online=group_score(truth, gt, rotations, reference, online, online_cuts, tolerance),
                final=(group_score(truth, gt, rotations, reference, final, final_cuts, tolerance)
                       if terminal else None))


def write_scores(path, result):
    """One row per run and evaluation set, without file paths or pose data."""
    fields = ("scope", "method", "run", "input_verified", "samples", "ate_cm",
              "pairs_2s", "rpe_2s_cm", "rpe_2s_deg", "rpe_2s_median_cm",
              "rpe_2s_p95_cm", "pairs_10s", "rpe_10s_cm", "rpe_10s_deg",
              "output", "first_output_s", "missing_intervals", "max_interval_s",
              "segments", "peak_step_error_cm", "peak_step_cm", "peak_step_at_s")

    def records():
        yield from (dict(scope="native", **row) for row in result["native"])
        for scope in ("final", "online", "common"):
            group = result[scope]
            if group is None:
                continue
            for row in group["scores"]:
                yield dict(scope=scope, samples=group["samples"], segments=group["segments"],
                           **row)
        for run, diagnostics in result["continuity"].items():
            info = diagnostics.get("imu_packets", {})
            if "all_packets" in info:
                yield dict(scope="packets", method="tiger/imu", run=run,
                           output=info["packets"], missing_intervals=info["gaps"],
                           max_interval_s=info["max_interval_ms"] * .001,
                           segments=diagnostics.get("segment_count"),
                           peak_step_error_cm=info.get("motion", {}).get("peak_cm"),
                           **info["all_packets"])

    with path.open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        table.writeheader()
        for row in records():
            source = row["method"].split("/")[0]
            if source == "tiger":
                row["input_verified"] = 1
            elif source == "orb":
                row["input_verified"] = int(row["run"] in result["verified_orb_inputs"])
            table.writerow({k: format(row[k], ".9g") if isinstance(row.get(k), float)
                            else row.get(k) for k in fields})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="EuRoC, TUM VI or KITTI adapter mav0 directory")
    parser.add_argument("--kitti", action="store_true",
                        help="KITTI mono/stereo VIO: numeric image names, camera-clock truth and "
                             "nearest RPE endpoint within half the respective sample period")
    parser.add_argument("--tum-vi", action="store_true",
                        help="Match the nearest packet in a continuous IMU interval and use "
                             "half a sample period for packet RPE on asynchronous TUM VI")
    parser.add_argument("--tiger", type=Path, nargs="+", required=True)
    parser.add_argument("--orb", type=Path, nargs="+", default=[],
                        help="Directories containing orb-tcw.txt and f_live.txt")
    parser.add_argument("--orb-config", type=Path,
                        help="ORB-SLAM3 YAML supplying the Tbc used by its tracker")
    parser.add_argument("--vins", type=Path, help="VINS online body trajectory in TUM format")
    parser.add_argument("--include-imu", action="store_true",
                        help="Also score published IMU packets near cam0 + offset (default 1 ms)")
    parser.add_argument("--include-gnss", action="store_true",
                        help="Score online ENU poses on the same exposures, including outages")
    parser.add_argument("--gnss-replay", type=Path,
                        help="Score a separate tiger_gnss_replay result for one Tiger VIO run")
    parser.add_argument("--include-pre-loop", action="store_true",
                        help="Also score the uncorrected input to the primary VI pose graph")
    parser.add_argument("--include-loop-variants", action="store_true",
                        help="Compare primary, pre-loop and alternate VI odometry on identical exposures")
    parser.add_argument("--csv", type=Path, help="Also save a compact table of all run scores")
    args = parser.parse_args()
    tbc = None
    if args.orb_config:
        import cv2
        config = cv2.FileStorage(str(args.orb_config), cv2.FILE_STORAGE_READ)
        tbc = config.getNode("Tbc").mat()
        config.release()
        if tbc is None or tbc.shape != (4, 4) or not np.isfinite(tbc).all():
            raise ValueError("Invalid Tbc in ORB configuration")
    result = compare(args.dataset, args.tiger, args.orb, tbc, args.vins, args.include_imu,
                     args.tum_vi, args.include_loop_variants, args.include_pre_loop, args.kitti,
                     args.include_gnss, args.gnss_replay)
    if args.csv:
        write_scores(args.csv, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
