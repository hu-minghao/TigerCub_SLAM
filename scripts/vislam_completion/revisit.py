"""Optional loop observations for offline BA. Uses only the first camera."""
import cv2
import numpy as np

from .inertial import log
from .tracks import Pixels, flow, geometry, measure


def neighbors(job, states, cam, pixels):
    """Retrieve by estimated pose only. A nearby pose gives no constraint."""
    head, pool = [], {}
    for frame in np.unique(pixels.frame):
        if head and job.time[frame]-job.time[head[-1]] < 225_000_000:
            continue
        indices = np.flatnonzero((pixels.frame == frame) & (pixels.side == 0))
        if len(indices) >= 40:
            head.append(frame)
            pool[frame] = indices
    if len(head) < 2:
        return [], pool
    center = np.array([states[i].p + states[i].r @ cam.p for i in head])
    rot = np.array([states[i].r @ cam.r for i in head])
    candidates = []
    for index, i in enumerate(head):
        dt = job.time[i]-job.time[head]
        distance = np.linalg.norm(center-center[index], axis=1)
        angle = np.arccos(np.clip(((rot*rot[index]).sum(axis=(1, 2))-1.)/2, -1., 1.))
        possible = (dt >= 5_000_000_000) & (distance < .25) & (angle < .25)
        if possible.any():
            costs = distance + .6*angle
            k = np.argmin(np.where(possible, costs, np.inf))
            candidates.append((costs[k], head[k], i))
    return sorted(candidates), pool


def verify(job, cameras, states, obs, world, occupied, i):
    """PnP checks the new observations. Its pose is never added as a prior."""
    cam = cameras[0]
    local_r, local_p, _, _ = geometry(job, cameras, states, obs)
    # Remove per-row rotation before estimating a central projection.
    rays = (local_r @ obs.ray[..., None])[..., 0] @ cam.r
    valid = rays[:, 2] > .30
    if valid.sum() < 20:
        return None
    xy = np.ascontiguousarray(rays[valid, :2]/rays[valid, 2:])
    matched, r, t, _ = cv2.solvePnPRansac(
        np.ascontiguousarray(world[valid]), xy, np.eye(3), None,
        flags=cv2.SOLVEPNP_EPNP, iterationsCount=150,
        reprojectionError=.016, confidence=.999)
    if not matched:
        return None
    wc = cv2.Rodrigues(r)[0].T
    wb = wc @ cam.r.T
    position = -wc @ t.ravel() - wb @ cam.p
    if (not np.isfinite(position).all() or not np.isfinite(wb).all() or
            np.linalg.norm(position-states[i].p) > .25 or
            np.linalg.norm(log(wb.T @ states[i].r)) > .12):
        return None
    # Re-check the actual raw pixels, with both row rotation and translation.
    body = (world-position) @ wb
    xyz = (local_r.transpose(0, 2, 1) @ (body-local_p)[..., None])[..., 0]
    error = np.linalg.norm(cam.project(xyz)-obs.uv, axis=1)
    inlier = (error < 3.) & (xyz[:, 2] > .15)
    if inlier.sum() < max(16, .45*len(error)):
        return None
    # Do not duplicate a pixel already used by an ordinary target factor.
    overlap = np.sum((occupied[:, None, :]-obs.uv[None, :, :])**2, axis=2).min(axis=0)
    keep = inlier & (overlap > 1.5**2)
    cells = np.floor(obs.uv[keep]/[cam.width/8, cam.height/6])
    if keep.sum() < 12 or len(np.unique(cells, axis=0)) < 5:
        return None
    return obs.select(keep)


def revisit(job, cameras, states, pixels, points, group, report):
    """Link independently measured new pixels to existing graph landmarks."""
    cam = cameras[0]
    candidates, pool = neighbors(job, states, cam, pixels)
    report["neighbor_count"] = len(candidates)
    matches = []
    for _, j, i in candidates[:32]:
        a, b = states[j], states[i]
        idx = pool[j]
        idx = idx[~np.isin(group[idx], group[pool[i]])]
        world = points[group[idx]]
        source = (world-a.p-a.r @ cam.p) @ a.r @ cam.r
        idx = idx[(source[:, 2] > .25) & (np.linalg.norm(source, axis=1) < 8.)]
        if len(idx) < 20:
            continue
        xy = pixels.uv[idx].astype(np.float32)
        rotation = (b.r @ cam.r).T @ (a.r @ cam.r)
        seeds = cam.project(pixels.ray[idx] @ rotation.T)
        uv, ok = flow(cam.read(job.time[j]), cam.read(job.time[i]), xy, seeds, cam.mask)
        if ok.sum() < 20:
            continue
        # Use point indices, not the original per-frame detector indices.
        obs = measure(job, i, 0, cam, uv[ok], group[idx[ok]])
        if obs is None or len(obs.frame) < 20:
            continue
        verified = verify(job, cameras, states, obs, points[obs.track], pixels.uv[pool[i]], i)
        if verified is None:
            continue
        report.setdefault("matches", []).append(dict(source=int(j), target=int(i),
                                                      measured=len(verified.frame)))
        matches.append(verified)
    if len(matches) < 3:
        return None
    return Pixels.concatenate(matches)
