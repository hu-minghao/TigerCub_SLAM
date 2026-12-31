"""Compare Tiger VI runs on common timestamps. ATE and RPE retain metric scale."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import compare_mono_vio as vio
import evaluate_euroc as euroc


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def camera_rotations(history, final, camera, sigma):
    """Summarize camera-local increments only on committed history solves."""
    prefix = f"cam{camera}_"

    def angles(row):
        values = [float(row[prefix + key]) for key in ("rx_rad", "ry_rad", "rz_rad")]
        if not np.all(np.isfinite(values)):
            raise ValueError("Non-finite camera rotation")
        return np.asarray(values)

    selected = [row for row in history if row["status"] == "optimized"]
    active = [angles(row) for row in selected if row[prefix + "active"] == "1"]
    result = dict(optimized=len(selected), active=len(active))
    if active:
        degrees = np.rad2deg(active)
        result.update(median_deg=np.median(degrees, axis=0).tolist(),
                      iqr_deg=np.ptp(np.percentile(degrees, [25, 75], axis=0), axis=0).tolist(),
                      saturated=int((np.max(np.abs(active), axis=1) >=
                                     .999 * min(.01, 3 * sigma)).sum()))
    if final:
        result["terminal_active"] = final[-1][prefix + "active"] == "1"
        result["terminal_deg"] = np.rad2deg(angles(final[-1])).tolist()
    return result


def diagnostics(run, manifest):
    result = {}
    sigma = manifest.get("multiview_camera_rotation_sigma_rad", 0.)
    if sigma > 0:
        history = read(run / "metric_history.csv")
        final = read(run / "multiview.csv") if (run / "multiview.csv").exists() else []
        result["camera_rotations"] = {
            f"cam{i}": camera_rotations(history, final, i, sigma)
            for i in [1, *manifest.get("auxiliary_cameras", [])]}
    if (run / "auxiliary_tracks.csv").exists():
        tracks = read(run / "auxiliary_tracks.csv")
        result["tracks"] = {
            "status": {s: sum(x["status"] == s for x in tracks)
                       for s in sorted(set(x["status"] for x in tracks))},
            **{k: sum(int(x[k]) for x in tracks)
               for k in ("cam0_matches", "cam1_matches", "proposals")}}
        history = [r for r in read(run / "metric_history.csv") if r["status"] == "optimized"]
        result["online_solves"] = len(history)
        if history:
            result["solves_with_shared"] = sum(int(x["shared_pixels"]) > 0 for x in history)
            result["solves_with_auxiliary"] = sum(int(x["auxiliary_pixels"]) > 0 for x in history)
            result["mean_pixels_per_solve"] = {
                k: float(np.mean([int(x[k]) for x in history]))
                for k in ("auxiliary_pixels", "shared_pixels")}
        if (run / "multiview.csv").exists():
            result["terminal"] = {r["stage"]: {k: int(r[k]) for k in (
                "auxiliary_pixels", "shared_pixels", "shared_points")}
                for r in read(run / "multiview.csv")}
    return result


def metrics(stamps, poses, truth, rotations, segments):
    score = vio.score(stamps, poses, truth, rotations, segments, tolerance_ns=20_000_000)
    error, delta, _ = euroc.relative_error_vectors(
        stamps, poses[:, :3], Rotation.from_quat(poses[:, 3:]).as_matrix(),
        truth, rotations, interval_ns=2_000_000_000, tolerance_ns=20_000_000,
        segments=segments)
    distances = np.linalg.norm(delta, axis=1)
    moving = distances >= .1
    if not moving.any():
        raise ValueError("No observable 2 s displacement above 10 cm")
    ratio = np.linalg.norm((delta + error)[moving], axis=1) / distances[moving]
    pct = 100 * (ratio - 1)
    return {**{k: score[k] for k in ("ate_cm", "rpe_2s_cm", "rpe_2s_deg", "pairs_2s")},
            "moving_pairs": len(pct), "median_bias_pct": float(np.median(pct)),
            "median_abs_pct": float(np.median(abs(pct))),
            "iqr_pct": float(np.percentile(pct, 75) - np.percentile(pct, 25)),
            "p95_abs_pct": float(np.percentile(abs(pct), 95)),
            "rmse_pct": float(np.sqrt(np.mean(pct ** 2)))}


def camera_poses(body, body_from_camera):
    """Place each estimate at the *same* physical camera centre as the mocap marker."""
    r = Rotation.from_quat(body[:, 3:])
    return np.c_[body[:, :3] + r.apply(body_from_camera[:3, 3]),
                 (r * Rotation.from_matrix(body_from_camera[:3, :3])).as_quat()]


def camera_truth(times, source, samples):
    """Use the raw camera TUM trace without a round trip through an estimated IMU pose."""
    if (len(source) < 2 or np.any(np.diff(source) <= 0) or
            times.min() < source[0] or times.max() > source[-1]):
        raise ValueError("Camera mocap timestamps must increase and cover the comparison")
    knots = (source-source[0])*1.e-9
    query = (times-source[0])*1.e-9
    xyz = np.column_stack([np.interp(query, knots, values) for values in samples[:, :3].T])
    rotations = Slerp(knots, Rotation.from_quat(samples[:, 3:]))(query).as_matrix()
    return xyz, rotations


def evaluate(dataset, runs, *, camera_truth_tum=None, labels=None):
    reports = {}
    names = [run.name for run in runs] if labels is None else labels
    if not runs or len(names) != len(runs) or len(set(names)) != len(runs):
        raise ValueError("Use a distinct name per run directory")
    raw_truth = None
    if camera_truth_tum is not None:
        raw_truth = vio.body_tum(camera_truth_tum)
        extrinsic = euroc.read_calibration(dataset / "cam0/sensor.yaml")
    cuts = set()
    for name, run in zip(names, runs):
        manifest = json.loads((run / "run.json").read_text())
        boundaries, continuity = vio.run_continuity(run, camera_clock=True)
        if not manifest["completed"]:
            raise ValueError(f"{run}: expected completed run")
        if raw_truth is not None and (boundaries or continuity["segment_count"] != 1
                                      or continuity["session_id_count"] != 1):
            raise ValueError(f"{run}: interrupted trajectory cannot enter paired camera scoring")
        cuts.update(boundaries)
        reports[name] = {"segments": continuity["segment_count"],
                         "breaks_ns": sorted(boundaries), **diagnostics(run, manifest)}
    camera = euroc.read_camera_times(dataset)
    for label, file, prefix in (("online", "online_poses.csv", "odom_from_body_"),
                                ("final", "trajectory_imu.csv", "")):
        if label == "final" and not all((run / file).exists() for run in runs):
            continue
        streams = [vio.canonical(*vio.body_csv(run / file, prefix), camera) for run in runs]
        common = streams[0][0]
        for stamps, _ in streams:
            common = np.intersect1d(common, stamps)
        if raw_truth is not None and len(common) < .95 * len(streams[0][0]):
            raise ValueError(f"{label}: less than 95% common timestamp coverage of the first run")
        valid, truth, rotations = euroc.read_truth(dataset, common, body=True)
        common = common[valid]
        if len(common) < 3:
            raise ValueError("Insufficient common ground truth timestamps")
        if raw_truth is not None:
            truth, rotations = camera_truth(common, *raw_truth)
        # Apply the union of restart boundaries to every method, so an
        # estimator with resets cannot improve by skipping difficult pairs.
        segments = vio.comparison_segments(common, euroc.reference_segments(dataset, common),
                                           cuts if label == "online" else ())
        for name, (stamps, poses) in zip(names, streams):
            selected = poses[np.searchsorted(stamps, common)]
            if raw_truth is not None:
                selected = camera_poses(selected, extrinsic)
            scores = metrics(common, selected, truth, rotations, segments)
            reports[name][label] = dict(available=len(stamps), common=len(common), **scores)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--camera-truth-tum", type=Path,
                        help="Score cam0 vs raw TUM. Use a common cam0 transform and the reference run first. "
                             "Require continuous trajectories and at least 95%% timestamp coverage")
    parser.add_argument("--labels", nargs="+", help="Distinct names for runs sharing a directory basename")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dataset, args.runs, camera_truth_tum=args.camera_truth_tum,
                              labels=args.labels), indent=2, allow_nan=False))
