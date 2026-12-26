#!/usr/bin/env python3
"""Describe the frontend timing tail inside and outside simulated foreground intervals."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def timing(mav0, runs):
    with (mav0 / "cam0/data.csv").open() as f:
        camera = [int(row[0]) for row in csv.reader(f) if row and not row[0].startswith("#")]
    settings = json.loads((mav0.resolve().parents[1] / "settings.json").read_text())
    intervals = settings["moving_intervals_s"]
    samples, during = [], []
    stages = ("frontend_total_ms", "local_map_ms", "pose_ms", "keyframe_mapping_ms",
              "optical_flow_ms", "candidate_tracking_ms", "relocalization_ms", "stereo_ms")
    modes = set()
    for run in runs:
        info = json.loads((run / "run.json").read_text())
        modes.add(info["mode"])
        if not info["completed"] or info["frames"] != len(camera) or len(modes) != 1:
            raise ValueError(f"Expected full replays of one camera mode at {run}")
        rows = read(run / "frontend_stages.csv")
        timeline = read(run / "frontend_timeline.csv")
        if not rows or len(rows) != len(timeline) or len(rows) > len(camera):
            raise ValueError(f"Incomplete frontend records at {run}")
        # The initial monocular bootstrap need not have stage timers.
        first = len(camera) - len(rows)
        for i, (row, tick) in enumerate(zip(rows, timeline), first):
            if (int(row["frame"]) != i or int(tick["frame"]) != i or
                    int(tick["timestamp_ns"]) != camera[i]):
                raise ValueError(f"Exposure mismatch at {run}, frame {i}")
            elapsed = (camera[i] - camera[0]) * 1.e-9
            during.append(any(lo <= elapsed < hi for lo, hi in intervals))
            samples.append([float(row[k]) for k in stages])
    data = np.array(samples)
    if not np.isfinite(data).all():
        raise ValueError("Expected finite timing samples")
    active = np.array(during)
    slow = data[:, 0] > 50.
    for period, mask in (("all", np.ones_like(active)), ("during", active), ("outside", ~active)):
        for group, subset in (("all", mask), ("within50", mask & ~slow), ("over50", mask & slow)):
            part = data[subset]
            if len(part) == 0:
                continue
            means = dict(zip(stages, np.round(np.mean(part, axis=0), 6)))
            yield dict(period=period, group=group, frames=len(part),
                       p90_ms=round(float(np.percentile(part[:, 0], 90)), 6), **means)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mav0", type=Path, help="prepared input from room1_stress.py")
    parser.add_argument("runs", type=Path, nargs="+", help="completed repeats of one configuration")
    args = parser.parse_args()
    report = list(timing(args.mav0, args.runs))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(report[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(report)
