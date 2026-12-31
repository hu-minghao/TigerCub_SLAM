"""Timestamped tracks for a moving iSuit wrist. No odometry or mocap inputs."""
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import prepare_worldcode as wc


# Small damping priors keep a single short window from changing its linearization
# point arbitrarily. The exported Schur information contains no such row.
PRIOR = np.repeat([np.deg2rad(.6), .006, np.deg2rad(.5), .004, np.deg2rad(.8), .005], 3)


class RigChart:
    """Free coordinates for one calibration policy, centred at the factory rig.

    With a fixed stereo length, translation uses two distances in metres
    on the factory tangent plane. All windows use the same coordinates.
    """
    def __init__(self, ref, lock_main_baseline=False, lock_primary=False):
        self.start = 6 if lock_primary else 0
        self.lock_main_baseline = lock_main_baseline
        self.prior = (np.delete(PRIOR, 11) if self.lock_main_baseline else PRIOR)[self.start:]
        if not self.lock_main_baseline:
            return
        self.t = np.array(ref[1, :3, 3], dtype=float)
        self.length = np.linalg.norm(self.t)
        if not np.isfinite(self.length) or self.length < 1.e-8:
            raise ValueError("Expected a nonzero main stereo baseline")
        u = self.t / self.length
        a = np.cross(u, np.eye(3)[np.argmin(np.abs(u))])
        a /= np.linalg.norm(a)
        self.basis = np.column_stack((a, np.cross(u, a)))
        self.index = 9 - self.start

    def direction(self, x):
        v = self.t + self.basis @ x[self.index:self.index+2]
        return v, np.linalg.norm(v)

    def lift(self, x):
        """Return physical increments in the original 18D order."""
        if self.lock_main_baseline:
            i = self.index
            v, norm = self.direction(x)
            dt = v * (self.length / norm) - self.t
            x = np.r_[x[:i], dt, x[i+2:]]
        return np.r_[np.zeros(self.start), x] if self.start else x

    def jacobian(self, x):
        if not self.lock_main_baseline:
            return np.eye(18)[:, self.start:]
        v, norm = self.direction(x)
        u = v / norm
        p = np.zeros((18, 17))
        p[:9, :9] = np.eye(9)
        p[9:12, 9:11] = (self.length / norm) * (np.eye(3) - np.outer(u, u)) @ self.basis
        p[12:, 11:] = np.eye(6)
        return p[:, self.start:]

    def expand_step(self, rig, trial, dx):
        """Expand the LM step, retaining local variables after the rig block."""
        if self.lock_main_baseline:
            i = self.index
            dt = self.lift(trial)[9:12] - (rig[1, :3, 3] - self.t)
            dx = np.r_[dx[:i], dt, dx[i+2:]]
        return np.r_[np.zeros(self.start), dx] if self.start else dx

    def coordinates(self, physical, trial):
        """Keep exact accumulated rotations and the proposed tangent coordinates."""
        if self.lock_main_baseline:
            physical = np.r_[physical[:9], trial[self.index:self.index+2], physical[12:]]
        return physical[self.start:]


def change(rig, delta):
    moved = rig.copy()
    d = np.reshape(delta, (3, 6))
    moved[:, :3, :3] = rig[:, :3, :3] @ Rotation.from_rotvec(d[:, :3]).as_matrix()
    moved[:, :3, 3] += d[:, 3:]
    return moved


def reference(calibration, pair):
    names = [*wc.PAIRS[pair], wc.UPPER[pair]]
    imu = wc.IMUS[pair][1]
    entries = {i["name"]: i["calibration"] for kind in ("camera", "imu")
               for i in calibration["sensors"][kind]}
    if (entries[names[0]]["ParentName"] != names[0] or
            any(entries[k]["ParentName"] != names[0] for k in [imu, *names[1:]])):
        raise ValueError("Expected an iSuit wrist rooted at its primary camera")
    rig = np.array([wc.relative_transform(entries, names[0], imu),
                    *[wc.relative_transform(entries, k, names[0]) for k in names[1:]]])
    identity = dict(device=calibration["alias"], version=str(calibration["calibrate_date"]),
                    cameras=names, imu=imu, pair=pair, reference=rig.tolist(),
                    intrinsics=[{k: entries[n][k] for k in ("ImageSize", "IntMat", "DistCoeff")}
                                for n in names], noise=entries[imu]["Noise"])
    return identity


def cameras_for(identity, sentinel_root):
    from calib_sentinel import pix
    from calib_sentinel.imu_calibration.solving.features import pinhole_xy

    cams = []
    for name, model in zip(identity["cameras"], identity["intrinsics"]):
        w, h = 960, 768
        matrix = pix.scale_intrinsics(model["IntMat"], *model["ImageSize"], w, h)
        dist = np.array(model["DistCoeff"])
        path = Path(sentinel_root) / "calib_sentinel/assets/mask/ISuit-V3" / (name + ".png")
        mask = pix.load_mask(str(path), w, h)
        if mask is None or not mask.any():
            raise ValueError(f"Missing camera mask {path}")
        y, x = np.nonzero(mask)
        _, valid = pinhole_xy(np.column_stack((x, y)), matrix, dist)
        mask[y[~valid], x[~valid]] = 0
        mask = cv2.erode(mask, np.ones((17, 17), np.uint8))
        cams.append(pix.FisheyeCamera(name, matrix, dist, w, h, mask))
    return cams


def aligned(videos, first, last, minimum=76):
    primary = videos[0]["frames"]
    maps = [dict(wc.pair_frames_by_timestamp(primary, v["frames"])) for v in videos[1:]]
    rows = []
    for i in sorted(set.intersection(*(set(m) for m in maps))):
        indices = [i, *[m[i] for m in maps]]
        stamps = [int(v["frames"][j]["frame_timestamps_ns"]) for v, j in zip(videos, indices)]
        if first < min(stamps) and max(stamps) < last:
            rows.append((indices, stamps))
    if len(rows) < minimum:
        raise ValueError("Too few synchronized three-camera frames")
    return np.array(rows, dtype=np.int64)


def frames(path, indices):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_N_THREADS, 1]) if hasattr(cv2, "CAP_PROP_N_THREADS") else cv2.VideoCapture(str(path))
    try:
        current = -1
        for index in indices:
            while current < index:
                if not cap.grab():
                    raise ValueError(f"Truncated video {path} at {index}")
                current += 1
            ok, image = cap.retrieve()
            if not ok or image.shape[:2] != (768, 960):
                raise ValueError(f"Cannot decode 960x768 image in {path}")
            yield cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()


def tracks(images, cams, stamps, line_delay):
    """Primary landmarks are shared with cam1. Cam2 has its own temporal parallax."""
    from calib_sentinel.camera_calibration import landmarks, scale_holdout

    a, b, c = images
    fa, pa, u = scale_holdout._tracks(a, cams[0])
    fc, pc, w = scale_holdout._tracks(c, cams[2])
    matched, pixels = [], []
    for i, (left, right) in enumerate(zip(a, b)):
        ids = np.flatnonzero(fa == i)
        if len(ids):
            uv, ok = landmarks._match(left, right, u[ids], cams[1])
            matched.extend(ids[ok])
            pixels.extend(uv[ok])
    if len(matched) < 100:
        from calib_sentinel.camera_calibration.bundle import DegenerateGeometry
        raise DegenerateGeometry("Too few shared pixels")
    result = {}
    for k, (f, p, xy) in enumerate([(fa, pa, u), (fa[matched], pa[matched], np.array(pixels)),
                                     (fc, pc, w)]):
        t = (stamps[f, k] - stamps[f, 0]) * 1.e-9 + (xy[:, 1] - cams[k].K[1, 2]) * line_delay
        result[f"obs{k}"] = np.column_stack((f, p, t, cams[k].unproject(xy)))
    return result


def image_block(stamps, images, imu_ns, gyro, accel, offset_ms):
    """Form a closed window from a live or replayed source. Times are integer ns."""
    if (stamps.ndim != 2 or stamps.shape[1] != 3 or stamps.dtype.kind != "i" or
            imu_ns.ndim != 1 or imu_ns.dtype.kind != "i" or not len(stamps) or not len(imu_ns)):
        raise ValueError("Expected signed integer camera and IMU timestamps")
    t = stamps[:, 0] + int(round(1.e6 * offset_ms))
    return dict(start_ns=int(min(imu_ns[0], stamps[0].min())),
                end_ns=int(max(imu_ns[-1], stamps[-1].max())),
                t=(t-t[0])*1.e-9, raw_t=(imu_ns-t[0])*1.e-9,
                gyro=gyro, accel=accel, images=images, stamps=stamps)


def image_windows(worldcode, identity, offset_ms, stride=None, *, check_all_imu=False, window_frames=38):
    """Yield synchronized image/IMU blocks before spending time on tracking."""
    if not worldcode.name.startswith("worldcode_" + identity["device"] + "_"):
        raise ValueError("Device mismatch")
    videos = [wc.pick_video(worldcode / "datacore_data", name, 960) for name in identity["cameras"]]
    record, _, ws, acc = wc.IMUS[identity["pair"]]
    stamps, gyro, accel = wc.read_imu_record(worldcode / "datacore_record" / record)
    if (len(stamps) < 3 or np.any(np.diff(stamps) <= 0) or
            (check_all_imu and not np.isfinite([gyro, accel]).all())):
        raise ValueError("Invalid IMU sequence")
    offset = int(round(1.e6 * offset_ms))
    span = 2*window_frames
    stride = span if stride is None else stride
    if stride < span:
        raise ValueError("Calibration windows cannot overlap")
    sync = aligned(videos, stamps[0]-offset+20000000, stamps[-1]-offset-20000000,
                   minimum=span if check_all_imu else 0)
    # Keep room for row motion and interpolation at each boundary.
    # Live input closes at the last selected frame, before the next skipped one.
    required = span if check_all_imu else span-1
    blocks = [sync[i:i+span:2] for i in range(0, len(sync)-required+1, stride)]
    if not blocks:
        return
    order = np.vstack(blocks)[:, 0]
    streams = [frames(v["path"], order[:, k]) for k, v in enumerate(videos)]
    try:
        for block in blocks:
            images = [[next(stream) for _ in block] for stream in streams]
            t = block[:, 1, 0] + offset
            lo = max(0, np.searchsorted(stamps, t[0])-1)
            hi = min(len(stamps), np.searchsorted(stamps, t[-1])+2)
            yield image_block(block[:, 1], images, stamps[lo:hi],
                              ws*gyro[lo:hi], acc*accel[lo:hi], offset_ms)
    finally:
        for stream in streams:
            stream.close()


def tracked(block, cameras, row_us):
    """Track a raw block or accept already tracked observations."""
    if "images" not in block:
        return block
    from calib_sentinel.camera_calibration.bundle import DegenerateGeometry
    data = block.copy()
    images = data.pop("images")
    try:
        data.update(tracks(images, cameras, data.pop("stamps"), 2.e-6 * row_us))
    except DegenerateGeometry as exc:
        data["failure"] = str(exc)
    return data


def windows(worldcode, identity, cameras, offset_ms, row_us):
    """Retain the original recording-level sampling schedule."""
    for block in image_windows(worldcode, identity, offset_ms, stride=120, check_all_imu=True):
        yield tracked(block, cameras, row_us)
