#!/usr/bin/env python3
"""Score metric body trajectories at identical camera timestamps on EuRoC."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import evaluate_euroc as euroc


def body_csv(path, prefix=""):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if any(row.get("valid", "1") != "1" for row in rows):
        raise ValueError(f"Invalid body poses in {path}")
    times = np.array([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
    keys = ("tx", "ty", "tz", "qx", "qy", "qz", "qw")
    poses = np.array([[float(row[prefix + k]) for k in keys] for row in rows])
    return times, poses


def body_tum(path):
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != 8 or not np.isfinite(data).all():
        raise ValueError(f"Expected TUM time, xyz and xyzw in {path}")
    return np.rint(data[:, 0] * 1e9).astype(np.int64), data[:, 1:]


def orb_tracking(path, dataset, body_from_camera=None):
    """TrackMonocular/TrackStereo successes, seconds and row-major T_CW."""
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != 13 or not np.isfinite(data).all():
        raise ValueError(f"Expected timestamp and 3x4 T_CW in {path}")
    cw = data[:, 1:].reshape(-1, 3, 4)
    bc = (euroc.read_calibration(dataset / "cam0/sensor.yaml")
          if body_from_camera is None else body_from_camera)
    bw = bc[:3, :3] @ cw[:, :, :3]
    if (not np.allclose(np.swapaxes(bw, 1, 2) @ bw, np.eye(3), atol=1e-4) or
            np.any(np.linalg.det(bw) < 0)):
        raise ValueError(f"Invalid tracking rotation in {path}")
    wb = Rotation.from_matrix(bw).inv()
    xyz = -wb.apply(cw[:, :, 3] @ bc[:3, :3].T + bc[:3, 3])
    return np.rint(data[:, 0] * 1e9).astype(np.int64), np.c_[xyz, wb.as_quat()]


def orb_final(path):
    """SaveTrajectoryEuRoC from an IMU mode, in nanoseconds and T_WB."""
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != 8 or not np.isfinite(data).all():
        raise ValueError(f"Expected EuRoC ns, xyz and xyzw in {path}")
    return np.rint(data[:, 0]).astype(np.int64), data[:, 1:]


def canonical(times, poses, camera):
    """Allow TUM rounding. Never associate a different exposure or reuse a pose."""
    if (len(times) < 3 or np.any(np.diff(times) <= 0) or
            not np.isfinite(poses).all() or
            not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1., atol=1e-3)):
        raise ValueError("Expected finite ordered unit-quaternion poses")
    return camera[exposure_indices(camera, times)], poses


def exposure_indices(camera, times):
    hi = np.searchsorted(camera, times).clip(1, len(camera) - 1)
    index = np.where(abs(camera[hi] - times) < abs(camera[hi-1] - times), hi, hi-1)
    if np.max(abs(camera[index] - times)) > 1_000_000 or np.any(np.diff(index) <= 0):
        raise ValueError("Each pose must match a distinct cam0 exposure within 1 ms")
    return index


def timing(camera, common, directories, logs):
    """Compare instrumented stages. Summed thread times are not latency."""
    feature = np.array([float(v) for v in re.findall(
        r"whole feature tracker processing costs: ([0-9.]+)",
        (logs / "feature.log").read_text())])
    # The first VINS callback only initializes the clock. Its feature timer
    # has no image stamp, so a dropped callback would invalidate association.
    if len(feature) != len(camera) - 1:
        raise ValueError("Require a complete VINS feature log, except the first image")
    rows = re.findall(r"VINS_PROCESS (\d+) ([0-9.]+)", (logs / "estimator.log").read_text())
    if not rows:
        raise ValueError("Missing VINS_PROCESS timestamp_ns elapsed_ms records")
    idx = exposure_indices(camera, np.array([int(t) for t, _ in rows], dtype=np.int64))
    estimator = np.full(len(camera), np.nan)
    estimator[idx] = [float(ms) for _, ms in rows]
    feature = np.r_[np.nan, feature]
    matched = np.searchsorted(camera, common)
    active = np.arange(matched[0], matched[-1] + 1)

    def stats(ms):
        if not np.isfinite(ms).all() or np.any(ms < 0):
            raise ValueError("Incomplete or invalid stage timings at requested exposures")
        return dict(count=len(ms), mean_ms=float(np.mean(ms)),
                    p95_ms=float(np.percentile(ms, 95)), over_50_ms=int((ms > 50).sum()))

    result = dict(vins_feature=stats(feature[active]),
                  vins_estimator_common=stats(estimator[matched]),
                  vins_stage_sum_common=stats(feature[matched] + estimator[matched]),
                  vins_stage_sum_per_input=stats(feature[active] +
                                                 np.nan_to_num(estimator[active])),
                  tiger={})
    for directory in directories:
        with (directory / "frontend_stages.csv").open() as stream:
            frames = list(csv.DictReader(stream))
        total = np.full(len(camera), np.nan)
        for row in frames:
            i = int(row["frame"])
            if not 0 <= i < len(camera) or not np.isnan(total[i]):
                raise ValueError(f"Invalid timing frame {i} in {directory}")
            total[i] = float(row["frontend_total_ms"])
        result["tiger"][directory.name] = dict(frontend_common=stats(total[matched]),
                                                frontend_per_input=stats(total[active]))
    return result


def nearest_packets(stamps, query, cuts, asynchronous=False):
    """Map exposure times to actual IMU packets, without interpolating dropout gaps."""
    hi = np.searchsorted(stamps, query).clip(1, len(stamps) - 1)
    index = np.where(abs(stamps[hi] - query) < abs(stamps[hi - 1] - query), hi, hi - 1)
    error = abs(stamps[index] - query)
    valid = error <= 1_000_000
    if asynchronous:
        # Independent clocks sweep through a full IMU period. Extend the
        # association only inside an uninterrupted pair of real packets.
        valid |= (~cuts[hi - 1] & (stamps[hi - 1] < query) & (query < stamps[hi]))
    return index, error, valid


def run_continuity(directory, *, camera_clock=False):
    """Get restart boundaries on the camera clock before intersecting streams."""
    cuts = set()
    diagnostics = {}
    anchors = {}
    if camera_clock:
        with (directory / "vislam.csv").open() as stream:
            anchors = {int(r["timestamp_ns"]) + int(r["offset_ns"]): int(r["timestamp_ns"])
                       for r in csv.DictReader(stream)}
    for filename, key, stamp in (("imu_odometry.csv", "segment", "last_update_ns"),
                                 ("online_poses.csv", "session_id", "timestamp_ns")):
        path = directory / filename
        if not path.exists():
            continue
        previous = None
        count = 0
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if key not in row:
                    break
                if row[key] != previous:
                    if previous is not None:
                        t = int(row[stamp])
                        cuts.add(anchors.get(t, t) if key == "segment" else t)
                    previous = row[key]
                    count += 1
        diagnostics[key + "_count"] = count
    path = directory / "vislam.csv"
    if path.exists():
        with path.open() as stream:
            diagnostics["status_counts"] = dict(Counter(row["status"] for row in csv.DictReader(stream)))
    return cuts, diagnostics


def comparison_segments(times, reference, cuts):
    # Every method must use the same pairs, including comparisons to a
    # trajectory with no restart labels. A short visual outage with continuous
    # IMU bridging is deliberately still scored across the outage.
    part = np.searchsorted(sorted(cuts), times, side="right") if cuts else np.zeros_like(times)
    return np.r_[0, np.cumsum((np.diff(reference) != 0) | (np.diff(part) != 0))]


def score(times, poses, truth, rotations, segments, *, tolerance_ns=1_000_000):
    xyz = poses[:, :3]
    r = euroc.matrix(Rotation.from_quat(poses[:, 3:]))
    aligned, _ = euroc.trajectory_alignment(xyz, truth, False)
    result = dict(ate_cm=100 * euroc.summarize(np.linalg.norm(aligned - truth, axis=1))["rmse"])
    for seconds in (.1, 1, 2, 10):
        suffix = f"{seconds}s"
        error, displacement, angles = euroc.relative_error_vectors(
            times, xyz, r, truth, rotations, interval_ns=round(seconds * 10**9),
            tolerance_ns=tolerance_ns, segments=segments)
        result[f"pairs_{suffix}"] = len(error)
        if not len(error):
            continue
        lengths = np.linalg.norm(error, axis=1)
        # Instantaneous map corrections can dominate an online RMSE.
        # Keep every pair and expose the distribution alongside that score.
        translation = euroc.summarize(lengths)
        rotation = euroc.summarize(angles)
        for stat, label in (("rmse", ""), ("median", "_median"), ("p95", "_p95")):
            result[f"rpe_{suffix}{label}_cm"] = 100 * translation[stat]
            result[f"rpe_{suffix}{label}_deg"] = rotation[stat]
        # Direction is ill-conditioned at rest. The motion mask is identical
        # across estimators because it only depends on ground truth.
        distance = np.linalg.norm(displacement, axis=1)
        moving = distance >= .1
        result[f"moving_pairs_{suffix}"] = int(moving.sum())
        if moving.any():
            direction = displacement[moving] / distance[moving, None]
            along = np.sum(error[moving] * direction, axis=1)
            across = error[moving] - along[:, None] * direction
            result[f"along_{suffix}_cm"] = 100 * euroc.summarize(abs(along))["rmse"]
            result[f"across_{suffix}_cm"] = 100 * euroc.summarize(
                np.linalg.norm(across, axis=1))["rmse"]
    # Diagnostic only. Reject stationary intervals where scale is unobservable.
    if np.linalg.norm(np.ptp(truth, axis=0)) >= 1. and np.linalg.norm(np.ptp(xyz, axis=0)) >= .1:
        rescaled, scale = euroc.trajectory_alignment(xyz, truth, True)
        result["diagnostic_scale_to_truth"] = scale
        result["diagnostic_sim3_ate_cm"] = 100 * euroc.summarize(
            np.linalg.norm(rescaled - truth, axis=1))["rmse"]
    # Use time rather than a fixed count so 10/20 Hz streams have the same bins.
    bins = (times - times[0]) // 25_000_000_000
    scales = []
    for i in np.unique(bins):
        use = bins == i
        local_truth = truth[use]
        local = xyz[use]
        if (len(local) >= 3 and np.linalg.norm(np.ptp(local_truth, axis=0)) >= 1.
                and np.linalg.norm(np.ptp(local, axis=0)) >= .1):
            _, scale = euroc.trajectory_alignment(local, local_truth, True)
            scales.append(dict(start_s=int(i) * 25, scale_to_truth=scale))
    result["diagnostic_25s"] = scales
    return result


def write_plot(path, times, truth, aligned, metrics, timings=None):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    titles = ["机体位置误差 · 全程 SE(3) 对齐",
              "局部尺度诊断 · 每 25 秒拟合，静止段省略",
              "平移误差分量 · 仅统计真值位移达到 10 cm 的区间"]
    heights = [.43, .27, .30]
    if timings:
        titles.append("处理耗时 · Tiger 同步前端含 VIBA，VINS 为两线程分段计时之和")
        heights.append(.32)
    fig = make_subplots(rows=len(titles), cols=1, row_heights=heights,
                        vertical_spacing=.09, subplot_titles=titles)
    seconds = (times - times[0]) * 1e-9
    colors = ("#64748b", "#94a3b8", "#007f78", "#2046ba", "#d05c18", "#9238b8", "#ad6b04")
    for i, (name, xyz) in enumerate(aligned.items()):
        error = 100 * np.linalg.norm(xyz - truth, axis=1)
        display = name.replace("/online", " · 首发").replace("/final", " · 最终")
        m = metrics[name]
        label = f"{display}  ·  ATE {m['ate_cm']:.2f} cm"
        if m["pairs_2s"]:
            label += f"  ·  2 s RPE {m['rpe_2s_cm']:.2f} cm / {m['rpe_2s_deg']:.3f}°"
        line = dict(color=colors[i % len(colors)], width=1.8)
        fig.add_trace(go.Scatter(x=seconds, y=error, name=label, legendgroup=name,
                                 mode="lines", line=line), row=1, col=1)
        scales = metrics[name]["diagnostic_25s"]
        fig.add_trace(go.Scatter(x=[s["start_s"] for s in scales],
                                 y=[s["scale_to_truth"] for s in scales],
                                 name=name, legendgroup=name, showlegend=False,
                                 mode="lines+markers", line=line), row=2, col=1)
        if metrics[name].get("moving_pairs_1s") or metrics[name].get("moving_pairs_2s"):
            fig.add_trace(go.Bar(x=["1 s 沿程", "1 s 横向", "2 s 沿程", "2 s 横向"],
                                 y=[metrics[name].get(f"{axis}_{t}s_cm")
                                    for t in (1, 2) for axis in ("along", "across")],
                                 name=display, legendgroup=name, showlegend=False,
                                 marker_color=line["color"], texttemplate="%{y:.2f}",
                                 textposition="outside", cliponaxis=False), row=3, col=1)
    fig.add_hline(y=1., row=2, col=1, line_dash="dot", line_color="#475569")
    fig.update_yaxes(title_text="位置误差 (cm)", row=1, col=1)
    fig.update_yaxes(title_text="估计轨迹到真值的尺度因子", row=2, col=1)
    fig.update_xaxes(title_text="距首个共同曝光的时间 (s)", row=2, col=1)
    fig.update_yaxes(title_text="平移 RMSE (cm)", rangemode="tozero", row=3, col=1)
    fig.update_xaxes(matches="x", row=2, col=1)
    if timings:
        series = [(name, stats["frontend_per_input"], stats["frontend_common"])
                  for name, stats in timings["tiger"].items()]
        series.append(("VINS-Mono", timings["vins_stage_sum_per_input"],
                       timings["vins_stage_sum_common"]))
        for i, (name, per_input, common) in enumerate(series):
            fig.add_trace(go.Bar(
                x=["全部输入均值", "全部输入 P95", "共同输出均值", "共同输出 P95"],
                y=[s[k] for s in (per_input, common) for k in ("mean_ms", "p95_ms")],
                name=name + " · 处理耗时", marker_color=colors[2*i % len(colors)],
                texttemplate="%{y:.2f}", textposition="outside", cliponaxis=False),
                row=4, col=1)
        fig.update_yaxes(title_text="计时合计 (ms)", rangemode="tozero", row=4, col=1)
    fig.update_layout(template="plotly_white", height=1350 if timings else 1000,
                      hovermode="x unified",
                      title=f"EuRoC 单目 VIO · {len(times):,} 个共同曝光 · 机体位姿 RMSE",
                      legend=dict(orientation="h", y=-.14))
    fig.write_html(path, include_plotlyjs=True)


def compare(dataset, directories, references, html=None, vins_timing=None,
            orb_online=None, orb_trajectory=None):
    for sensor in ("imu0", "state_groundtruth_estimate0"):
        transform = euroc.read_calibration(dataset / sensor / "sensor.yaml")
        if not np.allclose(transform, np.eye(4), atol=1e-8, rtol=0):
            raise ValueError(f"{sensor} frame differs from the EuRoC body frame")
    camera = euroc.read_camera_times(dataset)
    if len(camera) < 3 or np.any(np.diff(camera) <= 0):
        raise ValueError("Invalid cam0 timeline")
    streams = {}
    cuts = set()
    continuity = {}

    def add(key, stream):
        if key in streams:
            raise ValueError(f"Duplicate trajectory name {key}")
        streams[key] = canonical(*stream, camera)

    for directory in directories:
        info = json.loads((directory / "run.json").read_text())
        if not (info["completed"] and info["online_vislam"] and
                info["metric_scale"] and info["mode"] == "monocular"):
            raise ValueError(f"Expected a completed monocular VI run in {directory}")
        if info["camera_imu_offset_s"] != 0 or info["estimate_time_offset"]:
            raise ValueError("This comparison requires synchronized cam0 and IMU clocks")
        boundaries, continuity[directory.name] = run_continuity(directory)
        cuts.update(boundaries)
        add(directory.name + "/online", body_csv(directory / "online_poses.csv",
                                                 "odom_from_body_"))
        add(directory.name + "/final", body_csv(directory / "trajectory_imu.csv"))
    for path in references:
        add(path.stem, body_tum(path))

    if orb_online:
        add("ORB-SLAM3/online", orb_tracking(orb_online, dataset))
    if orb_trajectory:
        add("ORB-SLAM3/final", orb_final(orb_trajectory))

    times = camera
    for stamps, _ in streams.values():
        times = np.intersect1d(times, stamps)
    if len(times) < 3:
        raise ValueError("Insufficient common exposures")
    mask, truth, rotations = euroc.read_truth(dataset, times, body=True)
    times = times[mask]
    if len(times) < 3:
        raise ValueError("Insufficient common ground truth")
    segments = comparison_segments(times, euroc.reference_segments(dataset, times), cuts)
    metrics = {}
    aligned = {}
    for name, (stamps, poses) in streams.items():
        selected = poses[np.searchsorted(stamps, times)]
        metrics[name] = score(times, selected, truth, rotations, segments)
        metrics[name]["input_poses"] = len(poses)
        # A deliberately lower-rate estimator has lower exposure coverage.
        # Count gaps relative to its own period, not to the camera rate.
        gaps = np.diff(stamps)
        period = np.median(gaps)
        long = gaps[gaps > 1.5 * period]
        metrics[name].update(exposure_fraction=len(stamps) / len(camera),
                             native_period_ms=float(period) * 1e-6,
                             max_interval_ms=float(gaps.max()) * 1e-6,
                             long_intervals=len(long),
                             excess_gap_s=float(np.sum(long - period)) * 1e-9,
                             tail_without_poses_s=float(camera[-1] - stamps[-1]) * 1e-9)
        # Report startup before intersection with other trajectories.
        # Final map exports can contain retroactively reconstructed poses.
        if not name.endswith("/final"):
            metrics[name]["first_pose_frame"] = int(np.searchsorted(camera, stamps[0]))
            metrics[name]["first_pose_sensor_s"] = float(stamps[0] - camera[0]) * 1e-9
        if html:
            aligned[name], _ = euroc.trajectory_alignment(selected[:, :3], truth, False)
    result = dict(frame="body", alignment="SE3", samples=len(times),
                  camera_exposures=len(camera), continuity=continuity,
                  rpe_segments=int(segments[-1]) + 1,
                  start_ns=int(times[0]), end_ns=int(times[-1]), metrics=metrics)
    if vins_timing:
        result["timing"] = timing(camera, times, directories, vins_timing)
    if html:
        write_plot(html, times, truth, aligned, metrics, result.get("timing"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, action="append", default=[],
                        help="TUM trajectory of the IMU at image timestamps, repeatable")
    parser.add_argument("--html", type=Path, help="Optional standalone Plotly report")
    parser.add_argument("--vins-timing", type=Path, help="Directory with feature.log "
                        "and estimator.log containing VINS_PROCESS timestamp_ns elapsed_ms")
    parser.add_argument("--orb-online", type=Path,
                        help="TrackMonocular successes, seconds and row-major 3x4 T_CW")
    parser.add_argument("--orb-final", type=Path,
                        help="IMU_MONOCULAR SaveTrajectoryEuRoC body file, ns and xyz xyzw")
    args = parser.parse_args()
    print(json.dumps(compare(args.dataset, args.runs, args.reference, args.html,
                             args.vins_timing, args.orb_online, args.orb_final), indent=2))
