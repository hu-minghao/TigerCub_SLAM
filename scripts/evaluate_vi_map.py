#!/usr/bin/env python3
"""Score prior-frame body poses. Both recordings must share a surveyed world.

Only the original mapping run determines the SE(3) transform to ground truth.
The query run is never realigned. Reject interpolation across mocap outages.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import evaluate_euroc


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def covered(data, stamps, max_gap):
    with (data / "state_groundtruth_estimate0/data.csv").open() as stream:
        times = np.array([int(r[0]) for r in csv.reader(stream)
                          if r and not r[0].startswith("#")], dtype=np.int64)
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Expected increasing body reference timestamps")
    right = np.searchsorted(times, stamps).clip(1, len(times) - 1)
    left = right - 1
    mask = ((times[right] - times[left] <= max_gap) |
            (stamps == times[right]) | (stamps == times[left]))
    # In a drive outside mocap coverage the query can have valid map
    # positions without a single reference sample. Some SciPy versions
    # cannot evaluate a quaternion spline on an empty array.
    mask &= ((stamps >= times[0]) & (stamps <= times[-1]) &
             (evaluate_euroc.reference_segments(data, stamps) >= 0))
    if not mask.any():
        return mask, np.empty((0, 3)), np.empty((0, 3, 3))
    ok, xyz, rotations = evaluate_euroc.read_truth(data, stamps, body=True)
    return ok & mask, xyz[mask[ok]], rotations[mask[ok]]


def poses(rows, prefix=""):
    fields = ("tx", "ty", "tz", "qx", "qy", "qz", "qw")
    values = np.array([[float(r[prefix + c]) for c in fields] for r in rows])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite pose")
    return values[:, :3], Rotation.from_quat(values[:, 3:]).as_matrix()


def registered(mapping_data, mapping_run, gap, offset):
    rows = [row for row in read(mapping_run / "trajectory_imu.csv")
            if row.get("valid", "1") == "1"]
    stamps = np.array([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
    mask, truth, _ = covered(mapping_data, stamps + offset, gap)
    source = poses(rows)[0][mask]
    return align_survey(source, truth)


def align_survey(source, truth):
    source, truth = np.asarray(source), np.asarray(truth)
    if (source.shape != truth.shape or source.ndim != 2 or source.shape[1] != 3
            or not np.isfinite(source).all() or not np.isfinite(truth).all()):
        raise ValueError("Expected two finite, paired N x 3 survey trajectories")
    if (len(source) < 3 or np.linalg.matrix_rank(source - source.mean(axis=0)) < 2
            or np.linalg.matrix_rank(truth - truth.mean(axis=0)) < 2):
        raise ValueError("Insufficient noncollinear reference poses to establish the map gauge")
    cross = (truth - truth.mean(axis=0)).T @ (source - source.mean(axis=0))
    if np.linalg.matrix_rank(cross) < 2:
        raise ValueError("Degenerate cross-covariance in reference alignment")
    u, _, vt = np.linalg.svd(cross)
    r = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    t = np.mean(truth - source @ r.T, axis=0)
    rmse = np.sqrt(np.mean(np.sum((source @ r.T + t - truth)**2, axis=1)))
    return r, t, float(rmse), len(source)


def timing(query_run):
    def stats(values):
        a = np.asarray(values, dtype=float)
        if not np.isfinite(a).all() or np.any(a < 0):
            raise ValueError("Invalid timing measurement")
        return {"mean": float(a.mean()), **{f"p{k}": float(np.percentile(a, k))
                                           for k in (50, 90, 95, 99)}}
    result = {}
    path = query_run / "vi_map_queries.csv"
    if path.is_file() and (queries := read(path)):
        ms = [float(row["extract_ms"]) + float(row["search_ms"]) for row in queries]
        result["queries"] = {
            "count": len(queries), "processing_ms": stats(ms),
            "sensor_age_ms": stats([row["age_ms"] for row in queries]),
            **{k: sum(int(row.get(k, 0)) for row in queries)
               for k in ("projected", "learned_pairs", "joint_recovery", "sequence",
                         "weak_deferred", "verified", "accepted", "ambiguous", "stale")}}
        if "l3" in queries[0]:
            # Worker time is part of search_ms. Only count actual fallback
            # attempts for its percentiles, and measure owner copies separately.
            work = [float(r["l3_ms"]) for r in queries if float(r["l3_ms"]) > 0.]
            copies = [float(r["l3_capture_ms"]) for r in queries
                      if float(r["l3_capture_ms"]) > 0.]
            result["queries"].update(
                l3=sum(int(r["l3"]) for r in queries),
                l3_accepted=sum(int(r["l3"]) * int(r["accepted"]) for r in queries),
                l3_attempts=len(work), l3_ms=stats(work) if work else None,
                l3_capture_ms=stats(copies) if copies else None)
    path = query_run / "frontend_stages.csv"
    if path.is_file() and (frames := read(path)):
        ms = [float(r["frontend_total_ms"]) for r in frames]
        result["frontend"] = {"frames": len(ms), "within_50_ms": sum(t <= 50. for t in ms),
                              "processing_ms": stats(ms)}
    return result


def score(rows, reference, transform, mask, body=None):
    valid = np.array([v.get("valid", "1") == "1" for v in rows], dtype=bool)
    good = [v for flag, v in zip(mask & valid, rows) if flag]
    result = {"published": len(rows), "valid": int(valid.sum()), "truth": int(mask.sum()),
              "localized": len(good), "correct_10cm_2deg": 0, "correct_25cm_5deg": 0}
    if not good:
        return result
    pos, rot = poses(good) if body is None else body(good)
    r, t = transform
    xyz, orientation = reference
    err = np.linalg.norm(pos @ r.T + t - xyz[valid[mask]], axis=1)
    relative = orientation[valid[mask]].transpose(0, 2, 1) @ r @ rot
    angle = np.rad2deg(Rotation.from_matrix(relative).magnitude())
    result.update(rmse_m=float(np.sqrt(np.mean(err**2))),
                  p50_m=float(np.median(err)), p95_m=float(np.percentile(err, 95)),
                  max_m=float(err.max()), p95_deg=float(np.percentile(angle, 95)),
                  correct_10cm_2deg=int(np.sum((err <= .10) & (angle <= 2))),
                  correct_25cm_5deg=int(np.sum((err <= .25) & (angle <= 5))))
    return result


def cold_recall(directory, data, transform, offset, gap):
    """Split cold queries using surveyed camera centres and optical axes.

    Compute distances to all selected views, including those where one of the
    detectors failed to triangulate. Both detectors then have the same subsets.
    """
    rows = read(directory / "cold_queries.csv")
    references = read(directory / "reference_views.csv")
    if not rows or not references:
        raise ValueError("No probes or survey views")
    stamps = np.array([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
    mask, xyz, rotations = covered(data, stamps + offset, gap)
    pose_rows = [row for flag, row in zip(mask, rows) if flag]
    bc = evaluate_euroc.read_calibration(data / "cam0/sensor.yaml")
    centers = xyz + rotations @ bc[:3, 3]
    axes = rotations @ bc[:3, 2]
    world, t = transform
    survey, rr = poses(references)
    survey = survey @ world.T + t
    directions = rr[:, :, 2] @ world.T
    ranges = np.array([np.linalg.norm(survey - p, axis=1) for p in centers]).reshape(
        len(centers), len(survey))
    cosines = axes @ directions.T
    distance = ranges.min(axis=1)
    angle = np.rad2deg(np.arccos(np.clip(cosines.max(axis=1), -1., 1.)))
    result = {"selected_views": len(references),
              "all": score(rows, (xyz, rotations), transform, mask)}
    if "extract_ms" in rows[0]:
        for field in ("extract_ms", "search_ms"):
            result["mean_" + field] = float(np.mean([float(row[field]) for row in rows]))
    def subset(use):
        selected = [row for flag, row in zip(use, pose_rows) if flag]
        return score(selected, (xyz[use], rotations[use]), transform,
                     np.ones(len(selected), dtype=bool))

    for name, use in (("distance_ge_0.75m", distance >= .75), ("distance_ge_1m", distance >= 1.),
                      ("axis_ge_45deg", angle >= 45), ("axis_ge_60deg", angle >= 60)):
        result[name] = subset(use)

    # Approximate view overlap by testing BOTH thresholds on the same view.
    # These labels are offline diagnostics only. Occlusion and scene depth can
    # make a nearby view unhelpful or a distant one perfectly usable.
    by_stamp = {row["timestamp_ns"]: i for i, row in enumerate(references)}
    top = np.array([by_stamp.get(row.get("global_reference_ns"), -1)
                    for row in pose_rows], dtype=int)
    for radius, degrees in ((1, 30), (2, 50), (3, 60)):
        nearby = ((ranges <= radius + 1.e-9) &
                  (cosines >= np.cos(np.deg2rad(degrees)) - 1.e-9))
        possible = nearby.any(axis=1)
        group = subset(possible)
        if (top >= 0).any():
            group["global_top1_near"] = int(nearby[top >= 0, top[top >= 0]].sum())
        result[f"within_{radius}m_{degrees}deg"] = group
        if radius == 3:
            result["outside_3m_60deg"] = subset(~possible)
    return result


def l3_errors(shots, odometry, data, transform, gap, offset):
    """Compare the unfused proposal at its exposure with body ground truth."""
    stamps = np.array([int(v["timestamp_ns"]) for v in shots], dtype=np.int64)
    valid, truth, orientation = covered(data, stamps + offset, gap)
    # T_MB = T_MC T_OC^-1 T_OB. Use the actual per-frame extrinsic,
    # including rectification, and the original foreground odometry.
    mc, r_mc = poses(shots, "map_from_camera_")
    oc, r_oc = poses(shots, "odom_from_camera_")
    ob, r_ob = poses([odometry[v["timestamp_ns"]] for v in shots], "odom_from_body_")
    mo = r_mc @ r_oc.transpose(0, 2, 1)
    mb = mc + np.einsum("nij,nj->ni", mo, ob - oc)
    r, t = transform
    errors = [dict(frame=int(v["frame"]), timestamp_ns=int(v["timestamp_ns"]),
                   accepted=v["accepted"] == "1", position_m=None, rotation_deg=None)
              for v in shots]
    if valid.any():
        distance = np.linalg.norm(mb[valid] @ r.T + t - truth, axis=1)
        relative = orientation.transpose(0, 2, 1) @ r @ mo[valid] @ r_ob[valid]
        angle = np.rad2deg(Rotation.from_matrix(relative).magnitude())
        for i, d, a in zip(np.flatnonzero(valid), distance, angle):
            errors[i].update(position_m=float(d), rotation_deg=float(a))
    return errors


def evaluate(mapping_data, mapping_run, query_data, query_run, gap=30_000_000,
             map_offset=0, query_offset=0):
    r, t, error, count = registered(mapping_data, mapping_run, gap, map_offset)
    result = {"reference_rmse_m": error, "reference_count": count, "max_truth_gap_ns": gap,
              "world_from_map_rotation": r.tolist(), "world_from_map_translation": t.tolist()}
    if (query_run / "cold_queries.csv").exists():
        result["cold"] = cold_recall(query_run, query_data, (r, t), query_offset, gap)
        return result
    for label, filename in (("online", "vi_map_poses.csv"), ("final", "vi_map_final.csv"),
                            ("imu", "vi_map_imu.csv")):
        path = query_run / filename
        if label != "online" and not path.exists():
            continue
        rows = read(path)
        if label == "final" and (query_run / "trajectory_imu.csv").exists():
            # Older exports may include bootstrap placeholders. Only evaluate
            # times where the local estimator produced a real body pose.
            body_times = {row["timestamp_ns"] for row in read(query_run / "trajectory_imu.csv")
                          if row.get("valid", "1") == "1"}
            rows = [row for row in rows if row["timestamp_ns"] in body_times]
        stamps = np.array([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
        if not rows or np.any(np.diff(stamps) <= 0):
            raise ValueError(f"Empty or unordered poses in {path}")
        valid, xyz, rotation = covered(query_data, stamps + (0 if label == "imu" else query_offset), gap)
        result[label] = score(rows, (xyz, rotation), (r, t), valid)
        if label == "online":
            lock = next((row for row in rows if row["valid"] == "1"), None)
            if lock:
                result["lock_after_first_vi_s"] = (int(lock["timestamp_ns"]) - int(stamps[0])) * 1e-9
            odometry = query_run / "online_poses.csv"
            if not odometry.exists():
                continue
            queries = query_run / "vi_map_queries.csv"
            shots = ([q for q in read(queries) if q.get("l3") == "1"]
                     if queries.exists() else [])
            if not shots and not lock:
                continue
            by_time = {row["timestamp_ns"]: row for row in read(odometry)}
            if shots:
                result["l3_candidates"] = l3_errors(
                    shots, by_time, query_data, (r, t), gap, query_offset)
            if lock:
                # Compare the same odometer with only the first fix, on identical support.
                trans, rot = poses([lock], "map_from_odom_")

                def fixed(selected):
                    p, q = poses([by_time[row["timestamp_ns"]] for row in selected],
                                 "odom_from_body_")
                    return p @ rot[0].T + trans[0], rot[0] @ q
                result["first_fix_only"] = score(rows, (xyz, rotation), (r, t), valid, fixed)
    result.update(timing(query_run))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("map_mav0", "map_output", "query_mav0", "query_output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--max-gap-ms", type=float, default=30)
    parser.add_argument("--map-offset-ns", type=int, default=0)
    parser.add_argument("--query-offset-ns", type=int, default=0)
    args = parser.parse_args()
    metrics = evaluate(args.map_mav0, args.map_output, args.query_mav0, args.query_output,
                       int(args.max_gap_ms * 1e6), args.map_offset_ns, args.query_offset_ns)
    print(json.dumps(metrics, indent=2, allow_nan=False))
