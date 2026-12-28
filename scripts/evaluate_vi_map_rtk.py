#!/usr/bin/env python3
"""Conditionally score a persisted map against two RTK logs in a common frame.

Only the mapping session estimates the rigid transform. The transform is reused
unchanged on the second log. An unknown RTK origin, lever arm or height datum
can invalidate the measurement. Never use the scored positions for localization.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_rtk_vislam import interpolate, positions, read_csv, read_reference
from evaluate_vi_map import align_survey, read, timing


def paired(root, rows, ref, gap, lever, camera_clock):
    stamps = np.array([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
    if np.any(np.diff(stamps) <= 0):
        raise ValueError(f"Non-increasing pose times in {root}")
    if camera_clock:
        supported = np.ones(len(stamps), dtype=bool)
    else:
        times, states = read_csv(root / "vislam.csv")
        indices = np.searchsorted(times, stamps).clip(0, len(times)-1)
        supported = times[indices] == stamps
        offsets = np.array([int(s["offset_ns"]) for s in states], dtype=np.int64)
        stamps = stamps + offsets[indices]
    ok, truth = interpolate(*ref, stamps, gap)
    ok &= supported
    return positions(rows, "", lever)[ok], truth[ok]


def stats(source, target, rotation, translation):
    if not len(target):
        return {"matched": 0}
    delta = source @ rotation.T + translation - target
    xy = np.linalg.norm(delta[:, :2], axis=1)
    return {"matched": len(delta),
            "rmse_m": float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
            "xy_rmse_m": float(np.sqrt(np.mean(xy**2))),
            "xy_p95_m": float(np.percentile(xy, 95)),
            "xy_max_m": float(np.max(xy)),
            "z_median_signed_m": float(np.median(delta[:, 2]))}


def compare_rtk(survey, first, query, second, max_gap_ms=150., lever=(0., 0., 0.),
                camera_clock=False):
    gap = round(max_gap_ms * 1_000_000)
    if gap <= 0 or not np.isfinite(lever).all():
        raise ValueError("Invalid gap or IMU-to-antenna lever")
    _, base = read_csv(survey / "trajectory_imu.csv")
    src, dst = paired(survey, base, read_reference(first), gap, lever, camera_clock)
    r, t, _, _ = align_survey(src, dst)
    result = {"condition": "both RTK logs have the same coordinate frame and antenna convention",
              "lever_in_imu_m": list(lever), "camera_clock": camera_clock,
              "max_gap_ms": max_gap_ms, "survey": stats(src, dst, r, t),
              "rtk_from_map_rotation": r.tolist(), "rtk_from_map_translation_m": t.tolist()}
    ref = read_reference(second)
    for key, filename in (("online", "vi_map_poses.csv"), ("final", "vi_map_final.csv")):
        if key == "final" and not (query / filename).is_file():
            continue
        rows = read(query / filename)
        valid = [row for row in rows if row.get("valid", "1") == "1"]
        s = {"published": len(rows), "valid": len(valid), "matched": 0}
        if valid:
            src, dst = paired(query, valid, ref, gap, lever, camera_clock)
            s.update(stats(src, dst, r, t))
            if key == "online":
                result["lock_after_first_vi_s"] = (
                    int(valid[0]["timestamp_ns"]) - int(rows[0]["timestamp_ns"])) * 1e-9
        result[key] = s
    result.update(timing(query))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("survey", "survey_rtk", "query", "query_rtk"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--max-gap-ms", type=float, default=150.)
    parser.add_argument("--lever", nargs=3, type=float, default=(0., 0., 0.))
    parser.add_argument("--camera-clock", action="store_true")
    args = parser.parse_args()
    metrics = compare_rtk(args.survey, args.survey_rtk, args.query, args.query_rtk,
                          args.max_gap_ms, args.lever, args.camera_clock)
    print(json.dumps(metrics, indent=2, allow_nan=False))
