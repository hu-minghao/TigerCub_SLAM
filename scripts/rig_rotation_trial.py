"""Create a separate iSuit calibration file with a known camera rotation error."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from rig_observations import reference


def inject(calibration, pair, camera, axis, angle_deg):
    """Right-multiply the selected local camera rotation. Translations stay exact."""
    vector = np.asarray(axis, dtype=float)
    if (camera not in (1, 2) or vector.shape != (3,) or not np.isfinite(vector).all()
            or not np.isfinite(angle_deg) or not 0 < np.linalg.norm(vector) < np.inf):
        raise ValueError("Expected a secondary or upper camera and a finite nonzero axis")
    name = reference(calibration, pair)["cameras"][camera]
    copy = deepcopy(calibration)
    entry, = [row for row in copy["sensors"]["camera"] if row["name"] == name]
    extrinsic = entry["calibration"]["Ext"]
    old = Rotation.from_quat(np.roll(extrinsic["Rotation"], -1))
    error = Rotation.from_rotvec(np.deg2rad(angle_deg)*(vector/np.linalg.norm(vector)))
    extrinsic["Rotation"] = np.roll((old * error).as_quat(), 1).tolist()
    return copy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib-yaml", type=Path, required=True)
    parser.add_argument("--pair", choices=("left-hand", "right-hand"), required=True)
    parser.add_argument("--camera", type=int, choices=(1, 2), default=1)
    parser.add_argument("--axis", type=float, nargs=3, default=(1., 0., 0.), metavar=("X", "Y", "Z"),
                        help="Unit direction in the selected camera frame, default 1 0 0")
    parser.add_argument("--angle-deg", required=True, type=float)
    parser.add_argument("--out", type=Path, required=True, help="New trial YAML. Must not already exist")
    args = parser.parse_args()
    try:
        calibration = yaml.safe_load(args.calib_yaml.read_text())
        trial = inject(calibration, args.pair, args.camera, args.axis, args.angle_deg)
        content = yaml.safe_dump(trial)
        with args.out.open("x") as stream:
            stream.write(content)
    except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print("Created test calibration", args.out, "for", args.pair, "camera", args.camera,
          "axis", args.axis, "angle", args.angle_deg, "deg")


if __name__ == "__main__":
    main()
