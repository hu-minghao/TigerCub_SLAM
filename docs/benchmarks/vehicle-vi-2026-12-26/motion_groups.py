"""Group KITTI 00 online relative errors using reference motion only, after replay."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import compare_mono_vio as vio
import evaluate_euroc as euroc


def classify(times, truth, start, end, seconds=2):
    """Fit reference speeds sampled every ~0.5 s to v(t) = v0 + a*t."""
    sample = np.rint(np.linspace(start, end, 2 * seconds + 1)).astype(int)
    t = (times[sample] - times[start]) * 1e-9
    step = np.diff(truth[sample], axis=0)
    distances = np.linalg.norm(step, axis=1)
    speed = distances / np.diff(t)
    chord = truth[end] - truth[start]
    if speed.min() < 1. or np.linalg.norm(chord) < 1.:
        return "other"
    cosine = (step @ chord) / (distances * np.linalg.norm(chord))
    if cosine.min() < np.cos(np.deg2rad(3.)):
        return "other"
    x = (t[:-1] + t[1:]) * .5
    x -= x.mean()
    a = x @ speed / (x @ x)
    if np.mean((speed - speed.mean() - a*x)**2) > .2**2:
        return "other"
    if abs(a) <= .2:
        return "steady"
    return "accelerating" if abs(a) >= .5 else "other"


def chord_errors(delta, travel):
    """Signed displacement length error, independent of the start frame's rotation."""
    return np.linalg.norm(travel + delta, axis=1) - np.linalg.norm(travel, axis=1)


def compare(dataset, roots, *, stream="odom", seconds=2):
    filename, prefix = {
        "odom": ("online_poses.csv", "odom_from_body_"),
        "map": ("online_poses.csv", "map_from_body_"),
        "pre_loop": ("metric_loop_raw.csv", "odom_from_body_"),
    }[stream]
    camera = euroc.read_camera_times(dataset)
    times, streams, cuts = None, [], set()
    for root in roots:
        stamps, poses = vio.canonical(*vio.body_csv(root / filename, prefix), camera)
        if stream == "pre_loop":
            with (root / "online_poses.csv").open() as live:
                if not np.array_equal(stamps, [int(r["timestamp_ns"]) for r in csv.DictReader(live)]):
                    raise ValueError(f"Pre-loop and published exposure times differ in {root}")
        if ((times is not None and not np.array_equal(stamps, times)) or
                not np.array_equal(stamps, camera[-len(stamps):])):
            raise ValueError(f"Expected identical, complete online exposures in {root}")
        times = stamps
        streams.append(poses)
        cuts.update(vio.run_continuity(root, camera_clock=True)[0])
    mask, truth, rotations = euroc.read_truth(dataset, times, body=True)
    if not mask.all():
        raise ValueError("Expected complete reference poses")
    segments = vio.comparison_segments(times, euroc.reference_segments(dataset, times), cuts)
    # Match the nearest actual exposure. A fixed frame count would select
    # the wrong end for some longer intervals. Break ties toward the future.
    tol = int(np.ceil(np.median(np.diff(camera)) / 2))
    interval = seconds * 1_000_000_000
    target = times + interval
    ends = np.searchsorted(times, target).clip(1, len(times) - 1)
    ends -= np.abs(times[ends - 1] - target) < np.abs(times[ends] - target)
    starts = np.flatnonzero((np.abs(times[ends] - target) <= tol) &
                            (segments == segments[ends]))
    if not len(starts) or np.any(ends[starts] - starts < 2 * seconds):
        raise ValueError("Insufficient KITTI exposures to classify motion")
    labels = np.array([classify(times, truth, i, ends[i], seconds) for i in starts])
    for root, poses in zip(roots, streams):
        delta, travel, angle = euroc.relative_error_vectors(
            times, poses[:, :3], euroc.matrix(Rotation.from_quat(poses[:, 3:])),
            truth, rotations, interval, tol, segments=segments)
        if len(delta) != len(labels):
            raise ValueError("Pair count mismatch")
        for category in ("steady", "accelerating", "other", "all"):
            use = labels == category if category != "all" else np.ones(len(labels), dtype=bool)
            if not use.any():
                continue
            error = np.linalg.norm(delta[use], axis=1)
            lengths = chord_errors(delta[use], travel[use])
            yield [root.parent.name, root.name, category, len(error),
                   round(euroc.summarize(error)["rmse"], 6),
                   round(euroc.summarize(angle[use])["rmse"], 6),
                   round(np.percentile(error, 95), 6),
                   round(np.mean(np.linalg.norm(travel[use], axis=1)), 6),
                   round(np.sqrt(np.mean(lengths**2)), 6),
                   round(np.mean(lengths), 6)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", choices=("odom", "pre_loop", "map"), default="odom",
                        help="Published odometry, odometry before loop correction, or live local map")
    parser.add_argument("--seconds", type=int, choices=range(2, 11), default=2,
                        help="RPE interval in seconds, default 2")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["profile", "run", "group", "pairs", f"rpe_{args.seconds}s_m",
                     f"rpe_{args.seconds}s_deg", f"p95_{args.seconds}s_m",
                     "mean_chord_m", "chord_rmse_m", "chord_bias_m"])
    writer.writerows(compare(args.dataset, args.runs, stream=args.stream, seconds=args.seconds))
