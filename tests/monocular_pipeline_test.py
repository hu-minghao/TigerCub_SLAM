"""Exercise both input modes through the same executable and real images."""

import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

FRAMES = 240


def replay(executable, data, output, *flags):
    subprocess.run(
        [executable, "--euroc-dir", str(data), "--output", str(output),
         "--no-gui", "--profile-frontend", "--pose-every", "0",
         "--max-frames", str(FRAMES), *flags],
        check=True,
    )
    manifest = json.loads((output / "run.json").read_text())
    with (output / "trajectory.csv").open(newline="") as stream:
        trajectory = list(csv.DictReader(stream))
    assert manifest["completed"] and manifest["frames"] == FRAMES
    return manifest, trajectory


def main(executable, stereo):
    os.environ.pop("VSLAM_ENABLE_MONO_SIM3_LOOP", None)
    with (stereo / "cam0/data.csv").open(newline="") as stream:
        timestamps = [row[0] for row in csv.reader(stream)
                      if row and not row[0].startswith("#")][:FRAMES]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        mono = root / "mono"
        mono.mkdir()
        (mono / "cam0").symlink_to((stereo / "cam0").resolve(), target_is_directory=True)
        manifest, trajectory = replay(executable, mono, root / "single", "--monocular")
        assert manifest["mode"] == "monocular" and not manifest["metric_scale"]
        assert manifest["stereo_baseline_m"] == 0
        assert manifest["factor_kind"] == "monocular_left"
        anchor, second = trajectory[:2]
        assert anchor["timestamp_ns"] == timestamps[0]
        assert all(abs(float(anchor[key])) < 1e-9 for key in ("tx", "ty", "tz"))
        assert anchor["status"] == second["status"] == "mono_initialized"
        assert anchor["keyframe"] == second["keyframe"] == "1"
        initialization = json.loads(
            (root / "single/monocular_initialization.json").read_text())
        assert initialization["triangulated"] >= 40
        assert initialization["verified_tracks"] >= 24
        assert math.dist([float(second[key]) for key in ("tx", "ty", "tz")],
                         (0, 0, 0)) > 0.5
        second_index = timestamps.index(second["timestamp_ns"])
        assert initialization["second_frame"] == second_index
        assert [row["timestamp_ns"] for row in trajectory] == [
            timestamps[0], *timestamps[second_index:]]
        assert all(row["valid"] == "1" for row in trajectory)
        assert manifest["local_ba_budget"]["applied"] > 0
        with (root / "single/landmark_quality.csv").open(newline="") as stream:
            births = [row for row in csv.DictReader(stream)
                      if row["source"] == "monocular_temporal"]
        assert births and any(int(row["raw_keyframes"]) >= 2 for row in births)
        manifest, trajectory = replay(executable, stereo, root / "stereo")
        assert manifest["mode"] == "stereo" and manifest["metric_scale"]
        assert manifest["stereo_baseline_m"] > 0
        assert [row["timestamp_ns"] for row in trajectory] == timestamps


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
