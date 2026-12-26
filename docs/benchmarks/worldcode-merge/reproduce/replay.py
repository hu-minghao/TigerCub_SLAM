#!/usr/bin/env python3
"""Rebuild a single benchmark invocation with portable paths and frozen YAML."""

import argparse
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


def replay(recipe, name, program, mav0, dest=None):
    run = recipe["runs"][name]
    program, mav0 = program.resolve(strict=True), mav0.resolve(strict=True)
    version = name.split("/")[0]
    if digest(program) != recipe["reference_sha256"][version]:
        print("Binary differs from the recorded build. Check the source revision.", file=sys.stderr)
    for key, expected in recipe["inputs"][run["dataset"]].items():
        path = mav0 / key
        if not path.is_file() or digest(path) != expected:
            print(f"Different input metadata: {path}", file=sys.stderr)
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
    recipe_path = Path(__file__).resolve().parents[1] / "metrics/recipes.json"
    manifest = json.loads(recipe_path.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", help="VERSION/DATASET/CAMERA/PROFILE, or list")
    parser.add_argument("binary", nargs="?", type=Path)
    parser.add_argument("mav0", nargs="?", type=Path)
    parser.add_argument("--output", type=Path, help="new folder, omit for a configuration check only")
    a = parser.parse_args()
    if a.case == "list":
        for name, run in sorted(manifest["runs"].items()):
            print(name, run["dataset"])
    elif a.case not in manifest["runs"] or not a.binary or not a.mav0:
        parser.error("Provide an existing case, a binary path and the prepared mav0 folder")
    else:
        replay(manifest, a.case, a.binary, a.mav0, a.output)
