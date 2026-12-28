#!/usr/bin/env python3
"""Compare repeated VI map runs on the same exposures in a fixed survey frame.

The first --run is the coverage baseline. An optional --archive-run reuses the
same images for a repeatability check. It never supplies independent truth.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from evaluate_vi_map import covered, poses, read, registered, score


def indexed(path):
    rows = read(path)
    stamps = [int(row["timestamp_ns"]) for row in rows]
    if not rows or any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError(f"Expected nonempty increasing timestamps in {path}")
    return dict(zip(stamps, rows))


def valid(rows):
    return {s for s, row in rows.items() if row.get("valid", "1") == "1"}


def compare(mapping_data, mapping_run, query_data, runs, archive=None,
            gap=30_000_000, map_offset=0, query_offset=0):
    if len(runs) < 2 or len({name for name, _ in runs}) != len(runs):
        raise ValueError("Supply at least two runs with distinct names")
    tracks = [indexed(Path(d) / "vi_map_poses.csv") for _, d in runs]
    if any(not tracks[0].keys() & tr.keys() for tr in tracks[1:]):
        raise ValueError("No common exposures with the baseline. Check the input sequence")
    support = [valid(tr) for tr in tracks]
    common = set.intersection(*support)
    rotation, translation, _, _ = registered(mapping_data, mapping_run, gap, map_offset)
    stamps = np.array(sorted(set.union(*support)), dtype=np.int64)
    mask, xyz, orientations = covered(query_data, stamps + query_offset, gap)
    truth = {s: i for i, s in enumerate(stamps[mask])}

    reference, trusted = {}, set()
    if archive:
        reference = indexed(archive / "vi_map_final.csv")
        trusted = valid(reference)
        if (archive / "trajectory_imu.csv").exists():
            trusted &= valid(indexed(archive / "trajectory_imu.csv"))
        if not tracks[0].keys() & reference.keys():
            raise ValueError("The archive must be a replay of the same sequence")

    for (name, _), track, available in zip(runs, tracks, support):
        for label, group in (("all", available), ("common", common),
                             ("additional", available - support[0])):
            times = sorted(group & truth.keys())
            indices = np.array([truth[s] for s in times], dtype=int)
            metrics = score([track[s] for s in times], (xyz[indices], orientations[indices]),
                            (rotation, translation), np.ones(len(times), dtype=bool))
            same = sorted(group & trusted)
            row = dict(experiment=name, subset=label, frames=len(group),
                       lost=len(support[0] - available), gt_frames=len(times),
                       archive_frames=len(same))
            for key in ("rmse_m", "p95_m", "max_m", "correct_10cm_2deg"):
                if key in metrics:
                    row["gt_" + key] = metrics[key]
            if same:
                a = poses([track[s] for s in same])[0]
                b = poses([reference[s] for s in same])[0]
                errors = np.linalg.norm(a - b, axis=1)
                row.update(archive_rmse_m=float(np.sqrt(np.mean(errors**2))),
                           archive_p95_m=float(np.percentile(errors, 95)),
                           archive_max_m=float(errors.max()),
                           archive_worst_frame=track[same[errors.argmax()]].get("frame"))
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("map_mav0", "map_output", "query_mav0"):
        parser.add_argument(item, type=Path)
    parser.add_argument("--run", nargs=2, metavar=("LABEL", "OUTPUT"), action="append", required=True)
    parser.add_argument("--archive-run", type=Path)
    parser.add_argument("--max-gap-ms", type=float, default=30)
    parser.add_argument("--map-offset-ns", type=int, default=0)
    parser.add_argument("--query-offset-ns", type=int, default=0)
    args = parser.parse_args()
    records = list(compare(args.map_mav0, args.map_output, args.query_mav0, args.run,
                           args.archive_run, round(args.max_gap_ms * 1e6),
                           args.map_offset_ns, args.query_offset_ns))
    columns = ("experiment subset frames lost gt_frames gt_correct_10cm_2deg gt_rmse_m "
               "gt_p95_m gt_max_m archive_frames archive_rmse_m archive_p95_m "
               "archive_max_m archive_worst_frame").split()
    writer = csv.DictWriter(sys.stdout, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for record in records:
        writer.writerow({k: round(v, 6) if isinstance(v, float) else v
                         for k, v in record.items()})
