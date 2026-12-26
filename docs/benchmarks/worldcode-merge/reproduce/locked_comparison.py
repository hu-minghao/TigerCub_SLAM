#!/usr/bin/env python3
"""Compare the logged poses of two fixed-schedule runs, without alignment or resampling."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def load(path):
    with path.open(newline="") as f:
        data = list(csv.DictReader(f))
    if not data:
        raise ValueError(f"No data in {path}")
    return data


def compare(before, after):
    # A group specifies the field prefix and the first letter of its position fields.
    # Tracking and keyframe records are compared in full, including their order.
    streams = {"progress": [("", "t")], "trajectory": [("", "t")],
               "trajectory_imu": [("", "t")],
               "online_poses": [(p + "_", "t") for p in ("map_from_body", "odom_from_body", "map_from_odom")],
               "imu_odometry": [("", "p"), ("go_", "t")],
               "tracking_budget": [], "keyframe_events": []}
    for name, groups in streams.items():
        filename = name + ".csv"
        paths = [folder / filename for folder in (before, after)]
        hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
        a, b = (load(p) for p in paths)
        if len(a) != len(b) or list(a[0]) != list(b[0]):
            raise ValueError(f"Different sample counts or fields for {filename}")
        numeric = set()
        maximum = dict(max_position_m=0., max_angle_rad=0., max_speed_delta_m_s=0.)

        def values(fields):
            numeric.update(fields)
            arrays = [np.array([[float(row[k]) for k in fields] for row in rows]) for rows in (a, b)]
            if not all(np.isfinite(x).all() for x in arrays):
                raise ValueError(f"Nonfinite values in {filename}")
            return arrays

        for prefix, letter in groups:
            x, y = values([prefix + letter + k for k in "xyz"])
            u, v = values([prefix + "q" + k for k in "xyzw"])
            distance = np.max(np.linalg.norm(y - x, axis=1))
            angle = 0. if np.array_equal(u, v) else (
                Rotation.from_quat(u).inv() * Rotation.from_quat(v)).magnitude().max()
            maximum["max_position_m"] = max(maximum["max_position_m"], distance)
            maximum["max_angle_rad"] = max(maximum["max_angle_rad"], angle)
        if name == "imu_odometry":
            for prefix in ("v", "vb"):
                x, y = values([prefix + k for k in "xyz"])
                maximum["max_speed_delta_m_s"] = max(maximum["max_speed_delta_m_s"],
                                                     np.max(np.linalg.norm(y - x, axis=1)))
        # Never convert time stamps or version/segment IDs to floating point.
        exact = set(a[0]).difference(numeric)
        mismatches = sum(any(left[k] != right[k] for k in exact) for left, right in zip(a, b))
        if name != "imu_odometry":
            maximum.pop("max_speed_delta_m_s")
        yield dict(output=filename, rows=len(a), identical=hashes[0] == hashes[1],
                   other_field_mismatches=mismatches, sha256_reference=hashes[0],
                   sha256_candidate=hashes[1], **(maximum if groups else {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    table = list(compare(args.reference, args.candidate))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(k for r in table for k in r)),
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
