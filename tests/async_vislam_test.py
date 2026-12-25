"""The comparison path must consume only measurements already published."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def records(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def check(exe, sequence, output):
    config = Path(__file__).resolve().parents[1] / "config/vislam-accuracy-mono.yaml"
    subprocess.run([exe, "--euroc-dir", sequence, "--config", config,
                    "--monocular", "--no-gui", "--history-mode", "async",
                    "--profile-frontend", "--max-frames", "150", "--loop-model", "se3", "--compare-loop-models",
                    "--features", "320", "--ba-window", "8", "--ba-iterations", "4",
                    "--backend-threads", "1", "--cv-threads", "1", "--output", output],
                   check=True)
    info = json.loads((output / "run.json").read_text())
    assert info["completed"] and info["async_history"] and info["gravity_aligned"]
    assert info["compare_loop_models"] and info["loop_model"] == "se3"
    # The short prefix has no temporally independent place candidate.
    assert info["async_loop_closure"] and info["metric_loop_accepted"] == 0
    clock = records(output / "frontend_timeline.csv")
    assert all(int(row["published_steady_ns"]) > 0 for row in clock)
    assert all(int(b["published_steady_ns"]) > int(a["published_steady_ns"]) and
               int(b["timestamp_ns"]) > int(a["timestamp_ns"])
               for a, b in zip(clock, clock[1:]))
    published = records(output / "online_poses.csv")
    assert len(published) > 15
    for variant in ("raw", "alternative"):
        other = records(output / f"metric_loop_{variant}.csv")
        assert len(other) == len(published)
        for a, b in zip(published, other):
            assert a["timestamp_ns"] == b["timestamp_ns"]
            keys = [k for k in b if k.startswith("odom_from_body_")]
            assert len(keys) == 7
            x = np.array([float(a[k]) for k in keys])
            y = np.array([float(b[k]) for k in keys])
            np.testing.assert_allclose(x[:3], y[:3], atol=1.e-9)
            assert abs(abs(x[3:] @ y[3:]) - 1.) < 1.e-8
    window = records(output / "vislam.csv")
    assert any(int(row["checked_tracks"]) > 20 for row in window)
    assert all(0 <= int(row["inlier_tracks"]) <= int(row["checked_tracks"]) and
               float(row["innovation_m"]) >= 0 and float(row["innovation_rad"]) >= 0
               for row in window)
    history = records(output / "metric_history.csv")
    assert any(r["tracking_mode"] == "pixels" and
               int(r["tracking_inliers"]) >= 10 for r in history)
    assert all(r["tracking_mode"] in {"bootstrap", "transport", "inertial", "pixels"}
               for r in history)
    optimized = [r for r in history if r["status"] == "optimized"]
    assert optimized
    # The first graph and the live, already published body share an
    # exposure. Changing the graph's translation gauge must not create a
    # fictitious displacement in the next few images.
    first = optimized[0]
    if int(first["solve_frame"]) == int(history[0]["frame"]):
        offset = np.array([float(first[f"origin_{a}"]) for a in "xyz"])
        np.testing.assert_allclose(np.linalg.norm(offset),
                                   float(first["delta_m"]), atol=1.e-6)
        for row in optimized[1:]:
            if int(row["revisits"]) == 0:
                np.testing.assert_allclose([float(row[f"origin_{a}"]) for a in "xyz"],
                                           offset, atol=1.e-8)
    last = -1
    for r in optimized:
        assert last < int(r["solve_frame"]) < int(r["frame"])
        assert 0 < float(r["joint_age_s"]) <= 1.5
        last = int(r["solve_frame"])
    solves = records(output / "metric_solver.csv")
    for solve in solves:
        phases = [float(solve[k]) for k in ("revisit_ms", "align_ms", "fit_ms", "archive_ms")]
        assert min(phases) >= 0. and sum(phases) <= float(solve["solve_ms"]) + .1
        if solve["status"] == "optimized":
            assert phases[2] + .1 >= float(solve["ceres_ms"]) > 0.
    assert any(r["status"] == "optimized" and int(r["steps"]) > 0 and
               0. < float(r["ceres_ms"]) <= float(r["solve_ms"]) + .1 for r in solves)


with TemporaryDirectory() as directory:
    check(sys.argv[1], Path(sys.argv[2]), Path(directory))
