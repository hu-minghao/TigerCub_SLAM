"""Optional initial guess for long gaps with badly drifted published velocities."""
from dataclasses import replace

import gtsam as g
from gtsam.symbol_shorthand import B, V, X
import numpy as np

from .data import vector
from .inertial import State, exp
from .motion import bias, pose, sigmas
from .tracks import geometry, transform


def local_origin(job):
    """Choose an arbitrary position and heading, aligning tilt to gravity.

    This pose only seeds the image/IMU solver. It cannot be used as a
    trajectory anchor or as evidence of an existing world frame.
    """
    t = job.time+job.offset_ns
    if (len(t) < 12 or not job.imu.covers(t[0], t[-1])
            or np.any(job.sessions != job.sessions[0])):
        raise ValueError("Local initialization needs a continuous camera and IMU sequence")
    bg = vector(job.calibration, "bg") if "bgx" in job.calibration else np.zeros(3)
    ba = vector(job.calibration, "ba") if "bax" in job.calibration else np.zeros(3)
    dt, gyro, accel = job.imu.samples(t[0], min(t[-1], t[0]+2_000_000_000))
    increments = (gyro-bg) @ job.imu.response.T * dt[:, None]
    rotation, mean = np.eye(3), np.zeros(3)
    for h, step, half, measurement in zip(dt, exp(increments), exp(.5*increments), accel-ba):
        mean += h*(rotation @ half @ measurement)
        rotation = rotation @ step
    mean /= dt.sum()
    if not 7. < np.linalg.norm(mean) < 13.:
        raise ValueError("Unreliable gravity direction for local initialization")
    u = mean/np.linalg.norm(mean)
    target = -job.gravity/np.linalg.norm(job.gravity)
    axis = np.cross(u, target)
    sine, cosine = np.linalg.norm(axis), u @ target
    if sine > 1.e-9:
        r = exp(axis*(np.arctan2(sine, cosine)/sine))
    elif cosine < 0:
        axis = np.cross(u, np.eye(3)[np.argmin(np.abs(u))])
        r = exp(axis*(np.pi/np.linalg.norm(axis)))
    else:
        r = np.eye(3)
    return State(r, np.zeros(3), np.zeros(3), bg, ba, status="local_seed")


def gauge_noise(anchor, gravity):
    """Constrain the unobservable heading in the local tangent coordinates.

    Gravity can correct roll and pitch. With a single reference, translating
    all states or rotating everything about gravity leaves all IMU and pixel
    residuals unchanged. Pin just these four degrees of freedom tightly.
    """
    axis = anchor.r.T @ gravity / np.linalg.norm(gravity)
    covariance = np.diag([.018**2]*3+[.0005**2]*3)
    covariance[:3, :3] += (.0005**2-.018**2)*np.outer(axis, axis)
    return g.noiseModel.Gaussian.Covariance(covariance)


def propagate_reference(job, motion, states, begin, end, ref):
    """Predict LK rotations from raw gyros even at drifted published poses."""
    t = motion.t
    result = list(states)
    for step, stop in ((-1, begin-1), (1, end)):
        for i in range(ref+step, stop, step):
            result[i] = job.imu.predict(result[i-step], t[i-step], t[i], job.gravity)
    return result


def velocity_hints(job, cameras, states, pixels, begin, end):
    """Infer approximate short-term motion from derotated measured rays.

    A nominal scene distance gives the optimizer a starting point. Both this
    distance and the resulting velocity hints are discarded before VIBA.
    """
    px = pixels.select((pixels.side == 0) & (pixels.frame >= begin) & (pixels.frame < end))
    order = np.lexsort((px.frame, px.track))
    pairs = (np.diff(px.track[order]) == 0) & (np.diff(px.frame[order]) == 1)
    a, b = order[:-1][pairs], order[1:][pairs]
    zero = np.zeros(3)
    origin = list(states)
    for i in range(begin, end):
        origin[i] = replace(states[i], p=zero, v=zero)
    _, _, direction, center = geometry(job, cameras, origin, px)
    dt = (job.time[px.frame[b]] - job.time[px.frame[a]])*1.e-9 + px.dt[b] - px.dt[a]
    good = (dt > .005) & (dt < .18)
    good &= (direction[a]*direction[b]).sum(axis=1) > 0.
    a, b, dt = a[good], b[good], dt[good, None]
    ray = direction[a] + direction[b]
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    # Depth change is unobservable along the ray. Project it out and
    # subtract the motion due to rotation of the camera-IMU lever arm.
    normal = np.eye(3) - ray[:, :, None]*ray[:, None, :]
    rhs = transform(normal, (.65*(direction[a] - direction[b]) + center[a] - center[b])/dt)
    group = px.frame[a] - begin
    n = end-begin-1
    count = np.bincount(group, minlength=n)
    weights = np.ones(len(group))
    for width in (1., .3, .18, .10, .065):
        h, y = np.zeros((n, 3, 3)), np.zeros((n, 3))
        np.add.at(h, group, normal*weights[:, None, None])
        np.add.at(y, group, rhs*weights[:, None])
        v = np.linalg.solve(h + .001*np.eye(3), y[..., None])[..., 0]
        err = np.linalg.norm(transform(normal, v[group]) - rhs, axis=1)
        weights = 1./(1.+(err/width)**2)
    v = np.vstack([v[:1], .5*(v[1:]+v[:-1]), v[-1:]])
    valid = np.r_[False, (count[1:] >= 18) & (count[:-1] >= 18), False]
    return v, valid


def initialize_from_flow(job, motion, cameras, states, pixels, begin, end, info):
    """Start at one published body pose. Do not integrate corrupted velocity
    estimates from the last seconds of a failed tracking session.
    """
    ref = info["reference"]
    t = motion.t
    result = list(states)
    if len(cameras) == 1:
        # Once velocity priors are released, constant-speed monocular motion
        # does not determine scale. Avoid passing the nominal distance used
        # by the initial flow fit through as a metric estimate.
        times = t[begin:end]
        after = np.searchsorted(times, times+250_000_000)
        before = np.flatnonzero(after < len(times))
        if len(before) < 4:
            info["reason"] = "too_short_for_motion_check"
            return None
        after = after[before]
        speeds = np.array([s.v for s in result[begin:end]])
        avg = (speeds[after]-speeds[before])/((times[after]-times[before])[:, None]*1.e-9)
        variation = np.linalg.norm(avg-np.median(avg, axis=0), axis=1)
        info["acceleration_p90_m_s2"] = float(np.percentile(variation, 90))
        if info["acceleration_p90_m_s2"] < .15:
            info["reason"] = "insufficient_acceleration_variation"
            return None
    velocity, valid = velocity_hints(job, cameras, result, pixels, begin, end)
    info["velocity_hints"] = int(valid.sum())
    if valid.sum() < 10:
        info["reason"] = "insufficient_flow"
        return None
    dt = np.diff(t[begin:end])*1.e-9
    delta = .5*(velocity[1:]+velocity[:-1])*dt[:, None]
    position = np.vstack([np.zeros(3), np.cumsum(delta, axis=0)])
    position += result[ref].p-position[ref-begin]
    graph, initial = g.NonlinearFactorGraph(), g.Values()
    for i in range(begin, end):
        s = result[i]
        k = i-begin
        initial.insert(X(i), pose(s.r, position[k]))
        initial.insert(V(i), velocity[k])
        initial.insert(B(i), bias(job, s))
        if i == ref:
            graph.add(g.PriorFactorPose3(X(i), pose(s.r, s.p), sigmas(.15, .002)))
            graph.add(g.PriorFactorConstantBias(B(i), bias(job, s), sigmas(.15, .01)))
        if valid[k]:
            noise = g.noiseModel.Robust.Create(
                g.noiseModel.mEstimator.Huber.Create(1.8),
                g.noiseModel.Isotropic.Sigma(3, .04+.25*np.linalg.norm(velocity[k])))
            graph.add(g.PriorFactorVector(V(i), velocity[k], noise))
        if i > begin:
            motion.add(graph, i-1, i, result[i-1])
    params = g.LevenbergMarquardtParams()
    params.setMaxIterations(16)
    params.setDiagonalDamping(True)
    solution = g.LevenbergMarquardtOptimizer(graph, initial, params).optimize()
    costs = graph.error(initial), graph.error(solution)
    if not np.isfinite(costs).all() or costs[1] > costs[0]+1.e-7:
        info["reason"] = "smoother_diverged"
        return None
    info.update(initial_cost=costs[0], final_cost=costs[1])
    for i in range(begin, end):
        x, b = solution.atPose3(X(i)), solution.atConstantBias(B(i))
        result[i] = replace(result[i], r=x.rotation().matrix(), p=x.translation(),
                            v=solution.atVector(V(i)), ba=b.accelerometer(),
                            bg=np.linalg.solve(job.imu.response, b.gyroscope()))
    return result
