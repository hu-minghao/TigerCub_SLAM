#!/usr/bin/env python3
"""Offline check for the single moving plane in room1_stress.py.

Compare the same texels' projected positions in an older image under the
prescribed plane motion and a fixed world point. This idealized
calculation uses the ground truth at each centre row. It does not inspect
tracker internals or model residual shutter skew, depth errors or visibility.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
import evaluate_euroc
from room1_stress import radius


def surface(t):
    # Inverse of occlude() at the centre row. Sample 121 texels.
    texels = np.mgrid[0:205:20, 0:195:19].reshape(2, -1).T
    centre = [.68*np.sin(2.4*t) + .18*np.cos(5.1*t), .34*np.cos(1.8*t)]
    xy = (texels - [102, 97]) / 176. + centre
    return np.column_stack((xy, np.full(len(xy), .95)))


def measure(root, frame=288):
    data = root / "moving/mav0"
    calibration = yaml.safe_load((data / "cam0/sensor.yaml").read_text())
    times = evaluate_euroc.read_camera_times(data)
    valid, position, rotation = evaluate_euroc.read_truth(data, times)
    poses = dict(zip(np.flatnonzero(valid), zip(position, rotation)))
    seconds = (times - times[0]) * 1.e-9
    intervals = json.loads((root / "settings.json").read_text())["moving_intervals_s"]

    def project(p):
        norm = np.linalg.norm(p[:, :2], axis=1)
        rho = radius(np.arctan2(norm, p[:, 2]), calibration["distortion_coefficients"])
        return p[:, :2] * (rho / np.maximum(norm, 1.e-12))[:, None] * calibration["intrinsics"][:2]

    def disagreement(i, j):
        x, r = poses[i]
        y, s = poses[j]
        fixed = (surface(seconds[i]) @ r.T + x - y) @ s
        return np.linalg.norm(project(fixed) - project(surface(seconds[j])), axis=1)

    for lag in range(1, 6):
        samples = {}
        for i in poses:
            j = i - lag
            if j in poses and any(a <= seconds[j] < seconds[i] < b for a, b in intervals):
                samples[i] = disagreement(i, j)
        if frame not in samples:
            raise ValueError("Choose a frame inside an interval with valid prior poses")
        fraction = (np.array(list(samples.values())) <= 2.5).mean(axis=1)
        yield {"lag": lag, "valid_pairs": len(samples), "frame": frame,
               "median_px": round(float(np.median(samples[frame])), 4),
               "fraction_within_2.5px": round(float(fraction.mean()), 6),
               "majority_pairs": int(np.count_nonzero(fraction > .5))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Output directory of room1_stress.py")
    parser.add_argument("--frame", type=int, default=288)
    args = parser.parse_args()
    print(json.dumps(list(measure(args.root, args.frame)), indent=2))
