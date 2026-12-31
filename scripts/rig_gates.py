"""Cheap preconditions for a metric iSuit VI calibration, in SI units."""
import numpy as np


def motion_gate(data, metrics, window_frames=None, offset_ms=None):
    """Run before optical flow. A high rotation rate alone is insufficient."""
    t, raw, gyro, accel = [np.asarray(data[key]) for key in ("t", "raw_t", "gyro", "accel")]
    if (t.ndim != 1 or raw.ndim != 1 or len(t) < 24 or len(raw) < 100 or
            gyro.shape != (len(raw), 3) or accel.shape != gyro.shape or
            not all(np.isfinite(a).all() for a in (t, raw, gyro, accel))):
        return "invalid_samples"
    if window_frames is not None:
        expected = (window_frames-1)/15.
        if len(t) != window_frames or abs(t[-1]-t[0]-expected) > .10*expected:
            return "window_duration"
    elif not 1.8 <= t[-1]-t[0] <= 3.5:
        return "timing_gap"
    if (raw[0] > t[0] or raw[-1] < t[-1] or
            np.min(np.diff(t)) <= 0 or np.max(np.diff(t)) > .105 or
            np.min(np.diff(raw)) <= 0 or np.max(np.diff(raw)) > .012 or
            t[0]-raw[0] > .02 or raw[-1]-t[-1] > .02):
        return "timing_gap"
    if "stamps" in data:
        stamps = np.asarray(data["stamps"])
        if (stamps.shape != (len(t), 3) or stamps.dtype.kind not in "iu" or
                np.any(np.diff(stamps, axis=0) <= 0) or
                np.max(np.ptp(stamps, axis=1)) > 3_000_000 or
                not np.allclose((stamps[:, 0]-stamps[0, 0])*1.e-9, t, atol=1.e-8, rtol=0)):
            return "camera_sync"
        if window_frames is not None and offset_ms is not None:
            # Prevent a replay from making identical pixels look independent
            # by only changing the declared window boundaries.
            epoch = int(stamps[0, 0]) + round(offset_ms*1.e6)
            first = min(int(stamps[0].min()), epoch+round(raw[0]*1.e9))
            last = max(int(stamps[-1].max()), epoch+round(raw[-1]*1.e9))
            if first != int(data["start_ns"]) or last != int(data["end_ns"]):
                return "clock_mismatch"
    if "images" in data:
        images = data["images"]
        if ("stamps" not in data or len(images) != 3 or any(len(seq) != len(t) for seq in images)
                or any(img is None or img.shape != (768, 960) or img.dtype != np.uint8
                       for seq in images for img in seq)):
            return "invalid_images"
    # The two smaller eigenvalues measure rotation outside the dominant axis.
    eig = np.maximum(0., np.linalg.eigvalsh(np.cov(gyro.T)))
    am = np.linalg.norm(accel, axis=1)
    metrics.update(gyro_rms=float(np.sqrt(eig.sum())), multi_axis=float(np.sqrt(eig[:2].sum())),
                   accel_span=float(np.ptp(np.quantile(am, [.1, .9]))),
                   gyro_peak=float(np.max(np.linalg.norm(gyro, axis=1))), accel_peak=float(am.max()))
    return excitation_reason(metrics)


def excitation_reason(metrics):
    """Also used when replaying a recorded low-excitation interval."""
    if metrics["gyro_peak"] > 6. or metrics["accel_peak"] > 40.:
        return "excessive_motion"
    if metrics["gyro_rms"] < .35:
        return "weak_rotation"
    if metrics["multi_axis"] < .15:
        return "single_axis"
    # A changing direction of gravity in the IMU frame does not change its norm.
    if metrics["accel_span"] < .7:
        return "weak_acceleration"
    return None


def track_gate(data, metrics):
    """Reject poor coverage, short tracks and inconsistent stereo associations."""
    n = len(data["t"])
    for k in range(3):
        rows = np.asarray(data.get(f"obs{k}"))
        if (rows.ndim != 2 or rows.shape[1] != 6 or len(rows) < 120 or
                not np.isfinite(rows).all() or np.any(rows[:, :2] < 0) or
                np.any(rows[:, :2] != np.floor(rows[:, :2])) or
                np.max(rows[:, 0]) >= n or np.max(rows[:, 1]) > 1_000_000 or
                np.max(abs(rows[:, 2])) > .025 or
                np.max(abs(np.linalg.norm(rows[:, 3:], axis=1)-1.)) > 1.e-4):
            return f"invalid_obs{k}"
        frame, point = rows[:, :2].astype(np.int64).T
        keys = point*n + frame
        if len(np.unique(keys)) != len(keys):
            return f"duplicate_obs{k}"
        if k == 0:
            primary = keys
        if k == 1 and not np.isin(keys, primary).all():
            return "invalid_stereo_ids"
        counts = np.unique(point, return_counts=True)[1]
        long_tracks = int(np.sum(counts >= 4))
        spread = float(np.sqrt(max(0., np.linalg.eigvalsh(np.cov(rows[:, 3:5].T))[0])))
        metrics[f"cam{k}"] = dict(long_tracks=long_tracks, spread=spread, rows=len(rows))
        if len(np.unique(frame)) < n*.6 or long_tracks < 30 or spread < .12:
            return f"weak_tracks{k}"
    return None


def solution_gate(row):
    """Applied to the full solution and to all fixed-rig trials."""
    if "failure" in row:
        return str(row["failure"])
    if (not all(np.isfinite(row[key]).all() for key in ("motion_m", "accel_bias", "gyro_bias", "loss"))
            or len(row["loss"]) != 5 or min(row["loss"]) < 0):
        return "invalid_fit"
    if row["motion_m"] < .03:
        return "small_motion"
    if np.linalg.norm(row["accel_bias"]) > .6 or np.linalg.norm(row["gyro_bias"]) > .05:
        return "large_bias"
    return None
