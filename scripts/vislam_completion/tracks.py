"""Re-measure native pixels for offline BA. No point is a predicted pixel."""
from dataclasses import dataclass
import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .data import metadata, samples, vector
from .inertial import exp


def sensor(path):
    with path.open() as stream:
        # EuRoC files can be prefixed by the OpenCV version marker.
        return yaml.safe_load("".join(x for x in stream if not x.startswith("%YAML")))


class Camera:
    def __init__(self, job, side, adjustment):
        path = job.dataset / f"cam{side}"
        spec = sensor(path / "sensor.yaml")
        self.files = {int(r[0]): path / "data" / r[1] for r in samples(path / "data.csv")}
        self.width, self.height = map(int, spec["resolution"])
        fx, fy, cx, cy = spec["intrinsics"]
        self.k = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        self.d = np.asarray(spec["distortion_coefficients"], dtype=float)
        if (spec["camera_model"] != "pinhole" or self.d.size != 4 or
                spec["distortion_model"] not in {"equidistant", "radial-tangential", "radtan"}):
            raise ValueError(f"Unsupported native camera model at {path}")
        self.fisheye = spec["distortion_model"] == "equidistant"
        t = np.asarray(spec["T_BS"]["data"], dtype=float).reshape(4, 4)
        if side == 0 and "qbc_w" in job.calibration:
            # Preserve the calibrated inter-camera transform after any common
            # camera-to-IMU refinement by the first pass.
            bc = np.eye(4)
            bc[:3, :3] = Rotation.from_quat(vector(job.calibration, "qbc_", "xyzw")).as_matrix()
            bc[:3, 3] = vector(job.calibration, "tbc_")
            adjustment = bc @ np.linalg.inv(t)
        self.adjustment = adjustment
        t = adjustment @ t
        self.r, self.p = t[:3, :3], t[:3, 3]
        rs = metadata(job.folder / "rs_summary.json")
        self.delay = self.shift = 0.
        if rs.get("enabled", job.info.get("rolling_shutter", False)):
            self.delay = (rs["row_delay_s"][side] if "row_delay_s" in rs
                          else float(spec["row_delay"]))
            if "time_offset_s" in rs:
                # The override moves the rig on the IMU time axis. Keep the
                # original relative offsets between camera rows and the rig.
                recorded = int(job.calibration.get("offset_ns", job.offset_ns))
                self.shift = rs["time_offset_s"][side] - recorded * 1e-9
        mask = job.dataset / f"mask{side}.png"
        if mask.is_file():
            image = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Failed to read {mask}")
            image = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
            self.mask = cv2.erode(np.uint8(image > 127)*255, np.ones((7, 7), np.uint8))
        else:
            self.mask = np.full((self.height, self.width), 255, dtype=np.uint8)
        self.mask[:6] = self.mask[-6:] = 0
        self.mask[:, :6] = self.mask[:, -6:] = 0

    def read(self, timestamp):
        if timestamp not in self.files:
            raise ValueError(f"Missing synchronized camera sample at {timestamp}")
        path = self.files[timestamp]
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape != self.mask.shape:
            raise ValueError(f"Missing or incorrectly sized frame {path}")
        return img

    def unproject(self, pixel):
        fn = cv2.fisheye.undistortPoints if self.fisheye else cv2.undistortPoints
        uv = fn(pixel.astype(float).reshape(-1, 1, 2), self.k, self.d).reshape(-1, 2)
        rays = np.c_[uv, np.ones(len(pixel))]
        return rays / np.linalg.norm(rays, axis=1)[:, None]

    def project(self, rays):
        fn = cv2.fisheye.projectPoints if self.fisheye else cv2.projectPoints
        pixel, _ = fn(np.ascontiguousarray(rays).reshape(-1, 1, 3),
                      np.zeros(3), np.zeros(3), self.k, self.d)
        return pixel.reshape(-1, 2)


def flow(source, target, xy, seeds, mask):
    if not len(xy):
        return xy, np.zeros(0, bool)
    cfg = dict(winSize=(21, 21), maxLevel=3,
               criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, .015),
               flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    uv, ok, error = cv2.calcOpticalFlowPyrLK(source, target, xy, seeds.astype(np.float32), **cfg)
    good = (ok[:, 0] != 0) & np.isfinite(uv).all(axis=1) & (error[:, 0] < 22)
    uv[~good] = xy[~good]
    x, y = np.rint(uv).astype(int).T
    good &= (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    good[good] &= mask[y[good], x[good]] > 0
    if good.any():
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(target, source, uv[good], xy[good].copy(), **cfg)
        good[good] &= (ok2[:, 0] != 0) & (np.linalg.norm(back - xy[good], axis=1) < .8)
    return uv, good


def replenish(image, camera, xy, count):
    """Prefer spatial spread to many close corners on one moving object."""
    if len(xy) >= .85 * count:
        return np.empty((0, 2), np.float32)
    mask = camera.mask.copy()
    for p in np.rint(xy).astype(int):
        cv2.circle(mask, tuple(p), 11, 0, -1)
    corners = cv2.goodFeaturesToTrack(image, 4*count, .004, 11, mask=mask, blockSize=5)
    if corners is None:
        return np.empty((0, 2), np.float32)
    corners = corners[:, 0]
    combined = np.vstack([xy, corners])
    rays = camera.unproject(combined)
    cells = (combined / [camera.width/8, camera.height/6]).astype(int)
    order = np.zeros(48, dtype=int)
    rank = []
    for j, (x, y) in enumerate(cells):
        c = y*8 + x
        if rays[j, 2] > .14:
            if j >= len(xy):
                rank.append((order[c], j-len(xy)))
            order[c] += 1
    return corners[[j for _, j in sorted(rank)[:count-len(xy)]]]


@dataclass
class Pixels:
    track: np.ndarray
    frame: np.ndarray
    side: np.ndarray
    uv: np.ndarray
    ray: np.ndarray
    dt: np.ndarray
    gyro: np.ndarray
    accel: np.ndarray

    def select(self, mask):
        return Pixels(*(a[mask] for a in vars(self).values()))

    @classmethod
    def concatenate(cls, blocks):
        return cls(*(np.concatenate([getattr(x, name) for x in blocks])
                     for name in vars(blocks[0])))


def measure(job, i, side, camera, xy, ids):
    """Integrate angular rate between the body timestamp and the physical row."""
    t = job.time[i]+job.offset_ns
    imu = job.imu
    if not len(ids) or not imu.covers(t, t):
        return None
    dt = (xy[:, 1].astype(float)-camera.k[1, 2])*camera.delay + camera.shift
    ends = t + np.rint(dt * 1e9).astype(np.int64)
    a = max(0, np.searchsorted(imu.t, min(t, ends.min()))-1)
    b = min(len(imu.t), np.searchsorted(imu.t, max(t, ends.max()))+2)
    stamps = imu.t[a:b]
    # Work in relative seconds even for Unix-nanosecond recordings.
    u = (stamps-t)*1e-9
    gyro = imu.x[a:b, :3]
    area = np.cumsum(.5*(gyro[1:]+gyro[:-1])*np.diff(u)[:, None], axis=0)
    area = np.vstack([np.zeros(3), area])
    integral = np.array([np.interp(dt, u, axis) - np.interp(0., u, axis)
                         for axis in area.T]).T
    block = imu.breaks[np.searchsorted(imu.t, t)]
    right = np.clip(np.searchsorted(imu.t, ends), 0, len(imu.t)-1)
    left = np.maximum(0, np.searchsorted(imu.t, ends, side="right")-1)
    valid = ((ends >= stamps[0]) & (ends <= stamps[-1])
             & (imu.breaks[left] == block) & (imu.breaks[right] == block))
    rays = camera.unproject(xy)
    valid &= rays[:, 2] > .12
    n = int(valid.sum())
    if not n:
        return None
    return Pixels(ids[valid], np.full(n, i), np.full(n, side), xy[valid].astype(float),
                  rays[valid], dt[valid], integral[valid], np.tile(imu.at(t)[3:], (n, 1)))


def track(job, states, begin, end, cameras, count, backward):
    previous, previous_frame = None, None
    ids, xy = np.empty(0, int), np.empty((0, 2), np.float32)
    serial, blocks = 0, []
    cam = cameras[0]
    indices = range(end-1, begin-1, -1) if backward else range(begin, end)
    for i in indices:
        image = cam.read(job.time[i])
        if len(ids):
            old = states[previous_frame]
            rotation = (states[i].r @ cam.r).T @ (old.r @ cam.r)
            rays = cam.unproject(xy) @ rotation.T
            seeds = cam.project(rays)
            seeds[rays[:, 2] < .1] = xy[rays[:, 2] < .1]
            flowed, good = flow(previous, image, xy, seeds, cam.mask)
            xy, ids = flowed[good], ids[good]
        new = replenish(image, cam, xy, count)
        xy = np.vstack([xy, new])
        ids = np.r_[ids, np.arange(serial, serial+len(new))]
        serial += len(new)
        blocks.append(measure(job, i, 0, cam, xy, ids))
        if len(cameras) == 2 and len(ids):
            other = cameras[1]
            right = other.read(job.time[i])
            # Use a finite nominal range only as the initial optical-flow guess.
            rays = (.9 * cam.unproject(xy) @ cam.r.T + cam.p - other.p) @ other.r
            uv, ok = flow(image, right, xy, other.project(rays), other.mask)
            blocks.append(measure(job, i, 1, other, uv[ok], ids[ok]))
        previous, previous_frame = image, i
    blocks = [x for x in blocks if x is not None]
    if not blocks:
        return None
    return Pixels.concatenate(blocks)


def transform(r, x):
    return np.einsum("nij,nj->ni", r, x)


def geometry(job, cameras, states, pixels):
    """Freeze the sub-frame IMU motion at each VI linearization pass."""
    frames, sub = np.unique(pixels.frame, return_inverse=True)
    world_r, world_p, gyro, speed, accel = (
        np.asarray([getattr(states[i], key) for i in frames])[sub]
        for key in ("r", "p", "bg", "v", "ba"))
    dt = pixels.dt[:, None]
    delta = exp((pixels.gyro - gyro*dt) @ job.imu.response.T)
    body_r = delta @ np.asarray([c.r for c in cameras])[pixels.side]
    body_p = transform(delta, np.asarray([c.p for c in cameras])[pixels.side])
    body_p += transform(world_r.transpose(0, 2, 1), dt*(speed + .5*dt*job.gravity))
    body_p += .5*dt*dt*(pixels.accel - accel)
    directions = transform(world_r @ body_r, pixels.ray)
    centers = world_p + transform(world_r, body_p)
    return body_r, body_p, directions, centers


def triangulate(job, cameras, states, pixels, threshold):
    """Refit well-conditioned ray intersections, dropping moving/short tracks."""
    body_r, body_p, rays, centers = geometry(job, cameras, states, pixels)
    _, group = np.unique(pixels.track, return_inverse=True)
    n = int(group.max())+1
    normals = np.eye(3) - rays[:, :, None]*rays[:, None, :]
    rhs = transform(normals, centers)
    scale = np.array([c.k[0, 0] for c in cameras])[pixels.side]
    weights = np.ones(len(rays))
    for _ in range(3):
        h, b = np.zeros((n, 3, 3)), np.zeros((n, 3))
        np.add.at(h, group, normals * weights[:, None, None])
        np.add.at(b, group, rhs * weights[:, None])
        points = np.linalg.solve(h + 1.e-10*np.eye(3), b[..., None])[..., 0]
        delta = points[group] - centers
        length = np.maximum(1.e-10, np.linalg.norm(delta, axis=1))
        err = scale * np.linalg.norm(delta / length[:, None] - rays, axis=1)
        ok = (length > .1) & (length < 10.)
        weights = ok * np.minimum(1., threshold / np.maximum(1.e-8, err))**2
    keep = ok & (err < threshold)
    count = np.bincount(group[keep], minlength=n)
    left = np.bincount(group[keep & (pixels.side == 0)], minlength=n)
    condition = np.linalg.eigvalsh(h)[:, 0] > np.maximum(1, count) * .003**2
    reliable = (count >= 3) & (left >= 2) & condition
    keep &= reliable[group]
    return (pixels.select(keep), body_r[keep], body_p[keep],
            points[reliable], np.cumsum(reliable)[group[keep]]-1)
