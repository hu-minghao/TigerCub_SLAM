"""Check the physical gyro mounting convention, clock slicing and degeneracy."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import calibrate_imu_axes as axes


def test_alignment():
    # Independent generation at 200 Hz, camera at 20 Hz. Choose a large
    # epoch and a fractional sample offset to expose unsafe float timestamps.
    n = 2400
    epoch = 1_403_636_579_763_555_584
    stamps = epoch + 5_000_000 * np.arange(n + 1, dtype=np.int64)
    t = np.arange(n + 1) * .005
    omega = np.c_[.5 * np.sin(t * 1.4), 1.3 * np.cos(t), .8 * np.sin(t * .4)]
    bg = np.array([-.003, .021, .08])
    mount = Rotation.from_rotvec([.04, -.02, .03]).as_matrix()
    rates = omega @ mount.T + bg
    world = [np.eye(3)]
    for d in .0025 * (omega[:-1] + omega[1:]):
        world.append(world[-1] @ Rotation.from_rotvec(d).as_matrix())
    camera = stamps[::10]
    rotations = np.array(world)[::10]
    visual, data = axes.intervals(camera, rotations, stamps, rates)
    result = axes.solve(visual, data)
    assert result["accepted"] and result["held_out"] > 5
    np.testing.assert_allclose(result["R_IMUtoGYRO"], mount, atol=1e-7)
    np.testing.assert_allclose(result["gyro_bias_raw_rad_s"], bg, atol=1e-7)
    assert not axes.solve(visual, data, mount)["accepted"]
    # Slicing a constant angular velocity must preserve the exact duration.
    constant = np.tile([0., 0., .5], (len(stamps), 1))
    yaw = Rotation.from_rotvec(constant[::10] * t[::10, None]).as_matrix()
    visual, data = axes.intervals(camera[:-1] + 1_234_567, yaw[:-1], stamps, constant)
    np.testing.assert_allclose(data[:, :, 3].sum(axis=1), .25, atol=1e-12)
    with np.testing.assert_raises_regex(ValueError, "multi-axis"):
        axes.solve(visual, data)
    # Missing IMU packets must not turn into a long interpolated increment.
    valid = (t < 1.) | (t > 2.)
    _, reduced = axes.intervals(camera, rotations, stamps[valid], rates[valid])
    assert len(reduced) <= result["intervals"] - 4
    assert reduced[:, :, 3].max() <= .005000001


if __name__ == "__main__":
    test_alignment()
