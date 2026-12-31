"""Replay identical raw stereo/IMU exposures with different auxiliary constraints."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import yaml

from evaluate_auxiliary import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="prepared mav0 with cam0, cam1, cam2 and imu0")
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--offset-ms", type=float, required=True,
                        help="camera principal row to IMU clock offset, in ms")
    parser.add_argument("--global-iterations", type=int, default=10,
                        help="Final multiview VI iteration limit (default 10)")
    parser.add_argument("--rig-rotation-sigma-deg", type=float,
                        help="per-axis small-rotation prior for non-reference cameras, degrees")
    parser.add_argument("--modes", nargs="+", choices=("stereo", "temporal", "shared", "combined"),
                        default=("stereo", "temporal", "shared", "combined"))
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes):
        parser.error("each mode can be run once")
    if args.global_iterations < 1:
        parser.error("--global-iterations must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config/vislam-worldcode-fisheye.yaml").read_text())
    config["deterministic_vi_replay"] = True
    profile = args.output / "settings.yaml"
    profile.write_text(yaml.safe_dump(config, sort_keys=False))
    base = [str(args.binary.resolve()), "--euroc-dir", str(args.dataset.resolve()),
            "--config", str(profile.resolve()), "--image-mode", "auto", "--stereo-cycle",
            "--features", "250", "--cv-threads", "1", "--backend-threads", "1",
            "--ba-window", "8", "--ba-iterations", "4", "--visual-sigma", "0.5",
            "--loop-model", "off", "--history-mode", "sync", "--profile-frontend",
            "--record-online-odometry", "--no-revisits", "--track-outliers",
            "--rs-time-offset-ms", str(args.offset_ms), "--imu-offset-s", str(args.offset_ms / 1000),
            "--no-gui", "--offline-imu", "--imu", "--imu-solver", "multiview",
            "--imu-rounds", "1", "--global-iterations", str(args.global_iterations)]
    if args.rig_rotation_sigma_deg is not None:
        base.extend(["--rig-rotation-sigma-deg", str(args.rig_rotation_sigma_deg)])
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENCV_OPENCL_RUNTIME="disabled")
    runs = []
    for mode in args.modes:
        run = args.output / mode
        cmd = base + ["--output", str(run.resolve())]
        if mode != "stereo":
            cmd.extend(["--aux-camera", "2", "--aux-mode", mode])
        print(f"{mode} -> {run}", flush=True)
        with (args.output / f"{mode}.log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, env=env)
        runs.append(run)
    report = evaluate(args.dataset, runs)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, scores in report.items():
        print(name, scores["online"])


if __name__ == "__main__":
    main()
