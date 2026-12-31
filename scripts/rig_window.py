"""One local, metric, three-camera VI problem. Requires calib_sentinel 40ed9e9."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation

from rig_observations import PRIOR, RigChart, change

from calib_sentinel.camera_calibration import bundle as ba, landmarks, scale_holdout
from calib_sentinel.camera_calibration.bundle import DegenerateGeometry

# Six columns per physical edge, then gyro/accelerometer biases and gravity.
N_RIG = 18
LOCAL = N_RIG + 9


def difference(ref, rig):
    rot = ref[:, :3, :3].transpose(0, 2, 1) @ rig[:, :3, :3]
    return np.c_[Rotation.from_matrix(rot).as_rotvec(), rig[:, :3, 3]-ref[:, :3, 3]].ravel()


def split(row):
    return row[:, 0].astype(int), row[:, 1].astype(int), row[:, 2], row[:, 3:]


def primary_problem(data, ref, noise):
    """Bootstrap the primary trajectory without seeing the other cameras."""
    t = data["t"]
    raw = SimpleNamespace(t=data["raw_t"], gyro=data["gyro"], accel=data["accel"])
    imu = ba.Preintegration(t, raw, noise["GyroscopeNoiseDensity"], noise["AccelerometerNoiseDensity"])
    gyro = np.column_stack([np.interp(t, raw.t, a) for a in raw.gyro.T])
    f, ids, dt, rays = split(data["obs0"])
    state, primary, used = scale_holdout._initial_motion(
        imu, np.zeros(3), np.zeros(3), ref[0, :3, :3], ref[0, :3, 3], f, ids, rays, gyro, dt)
    src = np.full(len(state.points), -1, int)
    src[primary.point] = ids[used]
    return state, primary, imu, src


def secondary_sightings(data, src, gyro):
    """Associate by measured landmark ID only, before geometry-dependent filtering."""
    f, ids, dt, rays = split(data["obs1"])
    lookup = np.full(max(ids.max(), src.max())+1, -1, int)
    lookup[src] = np.arange(len(src))
    point = lookup[ids]
    right = ba.Sightings(f, point, np.ones(len(f), bool), rays, dt, np.zeros_like(dt), gyro)
    return subset(right, point >= 0)


def initialize(data, ref, noise, *, primary_init=None):
    """Bootstrap using temporal parallax and SI inertial samples, no fixed depths."""
    state, primary, imu, src = primary_init or primary_problem(data, ref, noise)
    gyro = primary.gyro

    # Restrict the total work per window. Subsample whole tracks in ID order.
    def subsample(xyz, obs, cap):
        if len(xyz) <= cap:
            return xyz, obs
        rows = np.linspace(0, len(xyz)-1, cap, dtype=int)
        keep = np.isin(obs.point, rows)
        return xyz[rows], subset(obs, keep, np.searchsorted(rows, obs.point[keep]))

    xyz, primary = subsample(state.points, primary, 110)
    if len(state.points) != len(xyz):
        src = src[np.linspace(0, len(state.points)-1, len(xyz), dtype=int)]
    state = replace(state, points=xyz)
    right = secondary_sightings(data, src, gyro)
    pred = (right.camera_points(state)[0] - ref[1, :3, 3]) @ ref[1, :3, :3]
    keep = (pred[:, 2] > 0) & (np.linalg.norm(ba.unit(pred) - right.bearing, axis=1) < .05)
    right = subset(right, keep)
    if (len(right.frame) < 80 or len(np.unique(right.point)) < 20 or len(np.unique(right.frame)) < 8):
        raise DegenerateGeometry("insufficient stereo support")

    f, ids, dt, rays = split(data["obs2"])
    wi = state.wi[f] @ ba.exp((gyro[f] - state.gyro_bias)*dt[:, None])
    upper_pose = ref[0] @ ref[2]
    centers = state.position[f] + state.velocity[f]*dt[:, None] + wi @ upper_pose[:3, 3]
    direction = ba.mul(wi @ upper_pose[:3, :3], rays)
    xyz, label, valid, good = landmarks.triangulate(centers, direction, ids)
    keep = valid[label] & good
    if np.sum(valid) < 20 or keep.sum() < 100:
        raise DegenerateGeometry("insufficient upper-camera parallax")
    point = (np.cumsum(valid)-1)[label[keep]]
    upper = ba.Sightings(f[keep], point, np.ones(keep.sum(), bool), rays[keep], dt[keep],
                         np.zeros(keep.sum()), gyro)
    xyz, upper = subsample(xyz[valid], upper, 95)
    upper.point += len(state.points)
    state = replace(state, points=np.vstack((state.points, xyz)))
    return state, [primary, right, upper], imu


def subset(obs, keep, point=None):
    return ba.Sightings(obs.frame[keep], obs.point[keep] if point is None else point, obs.secondary[keep],
                        obs.bearing[keep], obs.dt[keep], obs.row[keep], obs.gyro)


def system(state, rig, observations, imu):
    """Reuse Sentinel's row-time model. All three sensors share poses and IMU biases."""
    rows, cols, values, errors, losses = [], [], [], [], []
    offset = 0

    def append(loss, residual, blocks):
        nonlocal offset
        losses.append(float(loss))
        errors.append(residual.ravel())
        for first, block in blocks:
            i, j, k = np.nonzero(block)
            rows.append(offset+i*residual.shape[1]+j)
            cols.append(first+k if np.isscalar(first) else first[i]+k)
            values.append(block[i, j, k])
        offset += residual.size

    for k, obs in enumerate(observations):
        x = replace(state, ip=rig[0, :3, :3], tip=rig[0, :3, 3],
                    ps=rig[k, :3, :3], tps=rig[k, :3, 3])
        loss, residual, blocks = obs.linearize(x)
        g = blocks[0][1]
        blocks_here = [(0, g[:, :, :6]), (N_RIG, g[:, :, 12:15])]
        if k:
            blocks_here.append((6*k, g[:, :, 6:12]))
        blocks_here.extend((col-ba.GLOBAL+LOCAL, jac) for col, jac in blocks[1:])
        append(loss, residual, blocks_here)
    loss, residual, blocks = imu.linearize(state)
    append(loss, residual, [(N_RIG, blocks[0][1])] +
           [(col-ba.GLOBAL+LOCAL, jac) for col, jac in blocks[1:]])
    gravity = (np.linalg.norm(state.gravity)-9.8)/.01
    append(gravity**2, np.array([[gravity]]), [(N_RIG+6, ba.unit(state.gravity)[None, None]/.01)])
    n = LOCAL + 9*len(state.wi) + 3*len(state.points)
    jac = sparse.coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                            shape=(offset, n)).tocsr()
    # Fix the first pose, leave its velocity variable.
    free = np.r_[0:LOCAL, LOCAL+6:n]
    return np.array(losses), jac[:, free], np.concatenate(errors)


def step(state, dx):
    local = np.zeros(ba.GLOBAL + 9*len(state.wi) + 3*len(state.points))
    local[12:21] = dx[N_RIG:LOCAL]
    local[ba.GLOBAL+6:] = dx[LOCAL:]
    return state.step(local)


def marginal(jac, error, delta):
    """Eliminate poses, velocities, landmarks, gravity and biases before accumulation."""
    n = len(delta)
    h = (jac.T @ jac).tocsc()
    g = jac.T @ error
    cross = h[n:, :n].toarray()
    try:
        factor = splu(h[n:, n:], permc_spec="MMD_AT_PLUS_A")
        solve = factor.solve(np.column_stack((cross, g[n:])))
    except RuntimeError as exc:
        raise DegenerateGeometry("singular local variables") from exc
    info = h[:n, :n].toarray() - cross.T @ solve[:, :-1]
    info = .5*(info + info.T)
    gradient = g[:n] - cross.T @ solve[:, -1]
    # Express the local quadratic around the common factory chart.
    return info, info @ delta - gradient


def optimize(initial, ref, fixed=False, iterations=20, lock_main_baseline=False, lock_primary=False):
    """Levenberg-Marquardt with robust bearing loss and IMU preintegration."""
    state, obs, imu = initial
    rig = ref.copy()
    constrained = (lock_main_baseline or lock_primary) and not fixed
    chart = RigChart(ref, lock_main_baseline, lock_primary) if constrained else None
    sigma = chart.prior if chart else PRIOR
    n = len(sigma)

    def linearize(candidate, geometry, x):
        losses, jac, error = system(candidate, geometry, obs, imu)
        if chart:
            # Drop the radial direction before damping and Schur elimination.
            projected = jac[:, :N_RIG] @ sparse.csr_matrix(chart.jacobian(x))
            jac = sparse.hstack((projected, jac[:, N_RIG:]), format="csr")
        return losses, jac, error

    delta = np.zeros(n)
    losses, jac, error = linearize(state, rig, delta)
    prior = np.zeros(jac.shape[1])
    if not fixed:
        prior[:n] = sigma**-2
    first = n if fixed else 0
    cost = losses.sum()
    damping = 1.e-4
    for j in range(iterations):
        h = (jac.T @ jac).tocsc() + sparse.diags(prior, format="csc")
        g = jac.T @ error
        g[:n] += prior[:n]*delta
        scale = np.maximum(1.e-8, h.diagonal())
        if np.max(abs(g[first:])/np.sqrt(scale[first:])) < 1.e-5:
            break
        for trial in range(6):
            lhs = h + sparse.diags(scale*damping, format="csc")
            dx = np.zeros_like(g)
            try:
                dx[first:] = splu(lhs[first:, first:], permc_spec="MMD_AT_PLUS_A").solve(-g[first:])
            except RuntimeError as exc:
                raise DegenerateGeometry("singular normal equations") from exc
            if chart:
                trial_delta = delta + dx[:n]
                dx = chart.expand_step(rig, trial_delta, dx)
            updated, moved = step(state, dx), change(rig, dx[:N_RIG])
            d = difference(ref, moved)
            if chart:
                d = chart.coordinates(d, trial_delta)
            ls, jj, ee = linearize(updated, moved, d)
            new = ls.sum() + prior[:n] @ (d*d)
            if new < cost:
                change_cost = cost-new
                state, rig, cost, delta = updated, moved, new, d
                losses, jac, error = ls, jj, ee
                damping = max(damping/3., 1.e-9)
                break
            damping *= 10.
        else:
            raise DegenerateGeometry("no descent")
        if change_cost < 2.e-5 * max(cost, 1.):
            break
    else:
        raise DegenerateGeometry("iteration limit")
    stats = dict(loss=losses.tolist(), observations=[len(o.frame) for o in obs], iterations=j+1,
                 motion_m=float(np.linalg.norm(np.std(state.position, axis=0))),
                 gyro_bias=state.gyro_bias.tolist(), accel_bias=state.accel_bias.tolist())
    if not fixed:
        h, rhs = marginal(jac, error, delta)
        stats.update(delta=difference(ref, rig).tolist(), info=h.tolist(), rhs=rhs.tolist())
    return stats
