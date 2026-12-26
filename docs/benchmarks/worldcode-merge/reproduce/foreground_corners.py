#!/usr/bin/env python3
"""Measure foreground concentration on raw left images, independently of the tracker."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def concentration(root, scene):
    control = root / "readout/mav0/cam0"
    target = root / scene / "mav0/cam0"
    intervals = json.loads((root / "settings.json").read_text())["moving_intervals_s"]
    if (control / "data.csv").read_bytes() != (target / "data.csv").read_bytes():
        raise ValueError("Exposures or image names differ")
    with (control / "data.csv").open() as f:
        frames = [r for r in csv.reader(f) if r and not r[0].startswith("#")]
    samples = []
    kernel = np.ones((3, 3), dtype=np.uint8)
    for stamp, name in frames:
        t = (int(stamp) - int(frames[0][0])) * 1.e-9
        if not any(lo <= t < hi for lo, hi in intervals):
            continue
        before, after = (cv2.imread(str(d / "data" / name), cv2.IMREAD_GRAYSCALE)
                         for d in (control, target))
        if before is None or after is None or before.shape != after.shape:
            raise ValueError(f"Missing image or size mismatch at {stamp}")
        changed = cv2.morphologyEx((before != after).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        corners = cv2.goodFeaturesToTrack(after, 320, .01, 8)
        if corners is None:
            raise ValueError(f"No corners at {stamp}")
        u, v = corners[:, 0].astype(int).T
        samples.append((changed.mean(), changed[v, u].mean()))
    quantiles = np.percentile(samples, [5, 50, 95], axis=0)
    return dict(scene=scene, frames=len(samples),
                pixel_fraction_p05_p50_p95=quantiles[:, 0].tolist(),
                corner_fraction_p05_p50_p95=quantiles[:, 1].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="room1_stress.py output directory")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps([concentration(args.root, s) for s in ("moving", "crowd")], indent=2))
