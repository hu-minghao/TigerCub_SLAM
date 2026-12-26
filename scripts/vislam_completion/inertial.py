"""Timestamp-exact midpoint integration and two-sided body motion completion."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class State:
    r: np.ndarray  # world_from_body
    p: np.ndarray
    v: np.ndarray
    bg: np.ndarray
    ba: np.ndarray
    status: str = "tracking"
    keyframe: int = 0
    observations: int = 0


def exp(v):
    return Rotation.from_rotvec(v).as_matrix()


def log(r):
    return Rotation.from_matrix(r).as_rotvec()


class IMU:
    def __init__(self, times_ns, measurements, response, max_interval_ns):
        self.t = np.asarray(times_ns, dtype=np.int64)
        self.x = np.asarray(measurements, dtype=float)
        self.response = np.asarray(response, dtype=float)
        if (len(self.t) < 2 or self.x.shape != (len(self.t), 6)
                or not np.isfinite(self.x).all() or not (np.diff(self.t) > 0).all()
                or self.response.shape != (3, 3) or not np.isfinite(self.response).all()):
            raise ValueError("Invalid or non-increasing IMU measurements")
        # Ignore neither missing packets nor the uncovered ends of the log.
        self.measured_start, self.measured_end = self.t[0], self.t[-1]
        self.max_interval_ns = max_interval_ns
        self.breaks = np.r_[0, np.cumsum(np.diff(self.t) > max_interval_ns)]

    def hold_edges(self, first, last, limit_ns):
        """Permit zero-order hold only outside the physical recording.

        Extend just the ends needed by the exposure clock. Internal dropped
        packets and all original measurements retain their original times.
        """
        if not 0 <= limit_ns <= min(20_000_000, self.max_interval_ns):
            raise ValueError("Invalid IMU boundary hold limit")
        if 0 < self.measured_start - first <= limit_ns and self.t[0] == self.measured_start:
            self.t = np.r_[self.measured_start - limit_ns, self.t]
            self.x = np.vstack([self.x[0], self.x])
            self.breaks = np.r_[self.breaks[0], self.breaks]
        if 0 < last - self.measured_end <= limit_ns and self.t[-1] == self.measured_end:
            self.t = np.r_[self.t, self.measured_end + limit_ns]
            self.x = np.vstack([self.x, self.x[-1]])
            self.breaks = np.r_[self.breaks, self.breaks[-1]]

    def held_ns(self, t):
        """Signed distance to the closest real sample for an extended endpoint."""
        if not self.t[0] <= t <= self.t[-1]:
            return 0
        return int(t - min(self.measured_end, max(self.measured_start, t)))

    def covers(self, a, b):
        if not self.t[0] <= a <= b <= self.t[-1]:
            return False
        i = np.searchsorted(self.t, a, side="right") - 1
        j = np.searchsorted(self.t, b, side="left")
        return self.breaks[i] == self.breaks[j]

    def at(self, t):
        if not self.covers(t, t):
            raise ValueError("Timestamp outside continuous IMU coverage")
        i = max(1, np.searchsorted(self.t, t))
        f = (t - self.t[i-1]) / (self.t[i] - self.t[i-1])
        return (1 - f) * self.x[i-1] + f * self.x[i]

    def samples(self, a, b):
        if not a < b or not self.covers(a, b):
            raise ValueError("Missing, invalid or discontinuous IMU edge")
        i, j = np.searchsorted(self.t, a, side="right"), np.searchsorted(self.t, b)
        times = np.r_[a, self.t[i:j], b]
        readings = np.vstack((self.at(a), self.x[i:j], self.at(b)))
        mid = (readings[:-1] + readings[1:]) * .5
        return np.diff(times) * 1.e-9, mid[:, :3], mid[:, 3:]

    def predict(self, s, start, end, gravity):
        """Backward integration uses reversed samples and negative signed dt."""
        dt, omega, accel = self.samples(min(start, end), max(start, end))
        if end < start:
            dt, omega, accel = -dt[::-1], omega[::-1], accel[::-1]
        increments = ((omega - s.bg) @ self.response.T) * dt[:, None]
        full, half = exp(increments), exp(.5 * increments)
        r, p, v = s.r, s.p, s.v
        for h, dr, mid, specific in zip(dt, full, half, accel - s.ba):
            a = gravity + r @ mid @ specific
            p = p + (v + .5 * h * a) * h
            v = v + a * h
            r = r @ dr
        return State(r, p, v, s.bg, s.ba,
                     "imu_backward" if end < start else "imu_forward")


def blend(left, right, f, seconds):
    """Blend forward and backward solutions with zero slope at the anchors."""
    w, dw = f*f*(3 - 2*f), 6*f*(1 - f) / seconds
    return State(left.r @ exp(w * log(left.r.T @ right.r)),
                 (1 - w)*left.p + w*right.p,
                 (1 - w)*left.v + w*right.v + dw*(right.p - left.p),
                 (1 - w)*left.bg + w*right.bg, (1 - w)*left.ba + w*right.ba,
                 "imu_bidirectional")


def runs(mask):
    """Half-open intervals of true entries."""
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1).tolist(),
                    np.flatnonzero(edges == -1).tolist()))


def fill(data, max_extrapolation_s):
    """Do not connect an IMU dropout or a change of odometry frame."""
    t, imu, original = data.time + data.offset_ns, data.imu, data.original
    out = list(original)
    reasons = ["original" if s is not None else "missing" for s in original]
    gaps = []
    for begin, end in runs([s is None for s in original]):
        a, b = begin - 1, end
        left, right = a >= 0, b < len(t)
        gap = dict(first=begin, last=end-1, frames=end-begin, filled=0, left=a if left else None,
                   right=b if right else None)
        gaps.append(gap)
        if left and right and data.sessions[a] != data.sessions[b]:
            reasons[begin:end] = ["session_boundary"] * (end - begin)
            gap["rejected"] = "session_boundary"
            continue
        two = left and right and imu.covers(t[a], t[b])
        if left and right and not two:
            # A dropout is a hard boundary. Independent sides can be propagated
            # up to it. Never blend across it or count it as continuous coverage.
            gap["imu_break"] = True
        candidates = {}
        for start, step in ((a, 1), (b, -1)):
            if not 0 <= start < len(t):
                continue
            s = original[start]
            for j in range(start + step, b if step > 0 else a, step):
                if (not two and max_extrapolation_s is not None and
                        abs(t[j]-t[start]) > round(max_extrapolation_s * 1e9)):
                    for k in range(j, b if step > 0 else a, step):
                        if reasons[k] == "missing":
                            reasons[k] = "extrapolation_limit"
                    break
                if not imu.covers(min(t[j-step], t[j]), max(t[j-step], t[j])):
                    for k in range(j, b if step > 0 else a, step):
                        reasons[k] = "imu_discontinuity"
                    break
                s = imu.predict(s, t[j-step], t[j], data.gravity)
                if j in candidates:
                    if not two:
                        raise ValueError("Inconsistent IMU continuity check")
                    candidates[j] = blend(candidates[j], s,
                                          (t[j] - t[a])/(t[b] - t[a]),
                                          (t[b] - t[a]) * 1e-9)
                else:
                    candidates[j] = s
            if two and start == a:
                predicted = imu.predict(s, t[b-1], t[b], data.gravity)
                gap["closure_cm"] = float(100*np.linalg.norm(predicted.p - original[b].p))
                gap["closure_deg"] = float(np.rad2deg(np.linalg.norm(
                    log(predicted.r.T @ original[b].r))))
        for i, state in candidates.items():
            if not all(np.isfinite(v).all() for v in (state.r, state.p, state.v)):
                raise ValueError("Non-finite IMU propagation")
            out[i] = state
            reasons[i] = state.status
        gap["filled"] = len(candidates)
    return out, reasons, gaps


def connected(data, states, selected=None):
    """Connected output components. A gap must never enter a BA or an RPE pair."""
    t = data.time + data.offset_ns
    component = np.full(len(t), -1, dtype=int)
    n = -1
    previous = None
    for i in range(len(states)) if selected is None else np.flatnonzero(selected):
        if states[i] is None:
            previous = None
            continue
        if (previous is None or data.sessions[previous] != data.sessions[i]
                or not data.imu.covers(t[previous], t[i])):
            n += 1
        component[i] = n
        previous = i
    return component


def tail_anchor(data, filled, seconds):
    """Find a usable earlier anchor without extending IMU or session coverage.

    Only release an uninterrupted suffix of first-published states. A nominal
    camera gap or a request shorter than one sample must not consume the
    entire observed trajectory.
    """
    if seconds <= 0 or data.source != "online":
        return None
    valid = np.flatnonzero([s is not None for s in data.original])
    if len(valid) < 4:
        return None
    # On a raw camera timeline, intentional rate-limit omissions are neither
    # evidence of tracking loss nor breaks in the published trajectory.
    nominal = np.flatnonzero(getattr(data, "selected", np.ones(len(filled), bool)))
    last = int(valid[-1])
    pos = np.searchsorted(nominal, last)
    if pos+1 == len(nominal) or filled[nominal[pos+1]] is None:
        return None
    parts = connected(data, filled)
    if parts[nominal[pos+1]] != parts[last]:
        return None
    cutoff = data.time[last]-round(seconds*1e9)
    start = np.searchsorted(data.time[nominal], cutoff, side="right")-1
    if (start >= pos or start < 2 or parts[nominal[start-2]] != parts[last] or
            any(data.original[i] is None for i in nominal[start-2:pos])):
        return None
    return int(nominal[start]), last
