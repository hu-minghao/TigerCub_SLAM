#!/usr/bin/env python3
"""Rebuild a single benchmark invocation with portable paths and frozen YAML."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[4]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_streams(dataset, mav0):
    """Check actual image bytes in exposure order, including the right stream for mono."""
    index = Path(__file__).resolve().parents[1] / "metrics" / "foreground-inputs.csv"
    with index.open(newline="") as f:
        streams = [r for r in csv.DictReader(f) if r["dataset"] == dataset]
    if sorted(r["side"] for r in streams) != ["cam0", "cam1"]:
        raise ValueError(f"No paired stream digests for {dataset}")
    for row in streams:
        directory = mav0 / row["side"]
        state = hashlib.sha256()
        count = 0
        with (directory / "data.csv").open(newline="") as f:
            for entry in csv.reader(f):
                if not entry or entry[0].startswith("#"):
                    continue
                _, filename = entry
                if Path(filename).name != filename:
                    raise ValueError(f"Expected a single image filename in {directory}")
                state.update(hashlib.sha256((directory / "data" / filename).read_bytes()).digest())
                count += 1
        if count != int(row["frames"]) or state.hexdigest() != row["ordered_images_sha256"]:
            raise ValueError(f"Different image sequence in {directory}")
        if row["scoring_truth_sha256"]:
            truth = mav0 / "state_groundtruth_estimate0" / "data.csv"
            if digest(truth) != row["scoring_truth_sha256"]:
                raise ValueError(f"Different scoring reference in {truth}")


def replay(recipe, name, program, mav0, dest=None, verify=False):
    run = recipe["runs"][name]
    program, mav0 = program.resolve(strict=True), mav0.resolve(strict=True)
    version = name.split("/")[0]
    if digest(program) != recipe["reference_sha256"][version]:
        print("Binary differs from the recorded build. Check the source revision.", file=sys.stderr)
    for key, expected in recipe["inputs"][run["dataset"]].items():
        path = mav0 / key
        if not path.is_file() or digest(path) != expected:
            if verify:
                raise ValueError(f"Different input metadata: {path}")
            print(f"Different input metadata: {path}", file=sys.stderr)
    if verify:
        verify_streams(run["dataset"], mav0)
    env = dict(os.environ, **recipe["environment"])
    if run["disable_opencl"]:
        env["OPENCV_OPENCL_RUNTIME"] = "disabled"
    with TemporaryDirectory() as scratch:
        parent = Path(scratch) if dest is None else dest.resolve()
        if dest is not None:
            parent.mkdir(parents=True, exist_ok=False)
        yaml = parent / "settings.yaml"
        yaml.write_text(recipe["configs"][run["config"]])
        if digest(yaml) != run["config"]:
            raise ValueError("Frozen configuration digest mismatch")
        mapping = {"@mav0": str(mav0), "@yaml": str(yaml), "@out": str(parent / "run")}
        args = recipe["arguments"][run["arguments"]]
        cmd = [str(program)] + [mapping.get(word, word) for word in args]
        print(shlex.join(cmd), flush=True)
        # The default FBoW vocabulary is resolved from the repository root.
        subprocess.run([*cmd, "--check-config"], env=env, cwd=ROOT, check=True)
        if dest is not None:
            (parent / "binary.sha256").write_text(digest(program) + "\n")
            subprocess.run(cmd, env=env, cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", help="VERSION/DATASET/CAMERA/PROFILE, or list")
    parser.add_argument("binary", nargs="?", type=Path)
    parser.add_argument("mav0", nargs="?", type=Path)
    parser.add_argument("--output", type=Path, help="new folder, omit for a configuration check only")
    parser.add_argument("--foreground", action="store_true",
                        help="use the separate moving-foreground follow-up measurements")
    parser.add_argument("--verify-inputs", action="store_true",
                        help="require matching metadata, both image streams and scoring truth for foreground runs")
    a = parser.parse_args()
    if a.verify_inputs and not a.foreground:
        parser.error("--verify-inputs requires --foreground")
    filename = "foreground-recipes.json" if a.foreground else "recipes.json"
    recipe_path = Path(__file__).resolve().parents[1] / "metrics" / filename
    manifest = json.loads(recipe_path.read_text())
    if a.case == "list":
        for name, run in sorted(manifest["runs"].items()):
            print(name, run["dataset"])
    elif a.case not in manifest["runs"] or not a.binary or not a.mav0:
        parser.error("Provide an existing case, a binary path and the prepared mav0 folder")
    else:
        replay(manifest, a.case, a.binary, a.mav0, a.output, verify=a.verify_inputs)
