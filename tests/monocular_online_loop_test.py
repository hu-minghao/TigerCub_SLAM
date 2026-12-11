"""Verify a Sim3 correction is applied during monocular tracking, before drain."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def verify(output, dataset, image_mode="rectified"):
    run = json.loads((output / "run.json").read_text())
    assert run["completed"] and run["async_loop_closure"]
    assert run["mode"] == "monocular" and run["image_processing"] == image_mode
    assert run["stereo_baseline_m"] == 0 and not run["metric_scale"]
    assert run["local_ba_budget"]["applied"] > 0
    landmarks = json.loads((output / "landmark_quality.json").read_text())
    assert landmarks["source_counts"].get("monocular_temporal", 0) > 0
    with (output / "global_loop_events.csv").open() as stream:
        online = [row for row in csv.DictReader(stream)
                  if row["accepted"] == "true" and row["online_effect_frame"]]
    assert online, "No monocular correction was applied during tracking"
    effect_frame = int(online[0]["online_effect_frame"])
    assert run["frames"] - effect_frame >= 20, "Too few frames after the correction"
    with (output / "trajectory.csv").open() as stream:
        trajectory = list(csv.DictReader(stream))
    with (dataset / "cam0/data.csv").open() as stream:
        expected = [row[0] for row in csv.reader(stream)
                    if row and not row[0].startswith("#")]
    initialization = json.loads(
        (output / "monocular_initialization.json").read_text())
    second = initialization["second_frame"]
    assert [pose["timestamp_ns"] for pose in trajectory] == [
        expected[0], *expected[second:]]
    assert all(pose["valid"] == "1" for pose in trajectory)
    print(f"Verified {len(online)} online corrections, first at frame {effect_frame}, "
          f"and {len(trajectory)} valid poses")


def main(executable, dataset, image_mode="rectified"):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        input_path = root / "input"
        input_path.mkdir()
        (input_path / "cam0").symlink_to((dataset / "cam0").resolve(),
                                        target_is_directory=True)
        output = root / "run"
        subprocess.run(
            [executable, "--euroc-dir", str(input_path), "--monocular",
             "--image-mode", image_mode, "--output", str(output), "--no-gui",
             "--pose-every", "0"],
            check=True,
        )
        verify(output, dataset, image_mode)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), *sys.argv[3:])
