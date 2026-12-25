"""Optional GTSAM visual-inertial BA on a copy of the completed trajectory."""
from dataclasses import replace

import cv2
import numpy as np
try:
    import gtsam as g
    from gtsam.symbol_shorthand import B, L, V, X
except ImportError as exc:
    raise ImportError("Only --viba needs GTSAM 4.2 Python bindings") from exc

from .inertial import connected, fill, log, runs, tail_anchor
from .bootstrap import gauge_noise, initialize_from_flow, local_origin, propagate_reference
from .motion import Motion, bias, pose, sigmas
from .revisit import revisit
from .tracks import Camera, Pixels, geometry, track, transform, triangulate


def calibration(camera):
    k = camera.k
    args = (k[0, 0], k[1, 1], 0., k[0, 2], k[1, 2], *camera.d)
    if camera.fisheye:
        return g.Cal3Fisheye(*args), g.GenericProjectionFactorCal3Fisheye
    return g.Cal3DS2(*args), g.GenericProjectionFactorCal3DS2


def validation(cameras, out, pixels, local_r, local_p, points, group):
    frames, sub = np.unique(pixels.frame, return_inverse=True)
    wr = np.array([out[i].r for i in frames])[sub]
    wp = np.array([out[i].p for i in frames])[sub]
    body = transform(wr.transpose(0, 2, 1), points[group] - wp)
    xyz = transform(local_r.transpose(0, 2, 1), body-local_p)
    err = np.full(len(xyz), np.inf)
    for k, cam in enumerate(cameras):
        use = (pixels.side == k) & (xyz[:, 2] > .01)
        if use.any():
            err[use] = np.linalg.norm(pixels.uv[use] - cam.project(xyz[use]), axis=1)
    good = err < 2.5
    counts = np.bincount(group[good], minlength=len(points))
    good &= counts[group] >= 3
    rows, counts = np.unique(pixels.frame[good], return_counts=True)
    return {int(i): int(n) for i, n in zip(rows, counts)}, err


def solve(job, motion, cameras, states, pixels, begin, end, earlier, phase, threshold,
          full_online=False, reinitialize=False):
    """All poses, velocities, accel and gyro biases and world points are free.
    Original metric observations set the gauge with soft priors. Temporary
    anchors from the initialization sweep disappear from the final graph.
    """
    select = (pixels.frame >= begin) & (pixels.frame < end)
    info = dict(phase=phase, begin=begin, end=end, accepted=False)
    if not select.any():
        info["reason"] = "no_pixels"
        return None, {}, info
    px, local_r, local_p, points, group = triangulate(
        job, cameras, states, pixels.select(select), threshold)
    info.update(points=len(points), pixels=len(px.frame), imu_edges=end-begin-1)
    if len(points) < 12 or len(px.frame) < 60:
        info["reason"] = "insufficient_structure"
        return None, {}, info
    if phase == "revisit":
        extra = revisit(job, cameras, states, px, points, group, info)
        if extra is None:
            info["reason"] = "no_verified_revisit"
            return None, {}, info
        r, p, _, _ = geometry(job, cameras, states, extra)
        px = Pixels.concatenate([px, extra])
        local_r = np.concatenate([local_r, r])
        local_p = np.concatenate([local_p, p])
        group = np.r_[group, extra.track]
        info.update(revisit_pixels=len(extra.frame), pixels=len(px.frame))
    graph, initial = g.NonlinearFactorGraph(), g.Values()
    priors = 0
    for i in range(begin, end):
        s = states[i]
        initial.insert(X(i), pose(s.r, s.p))
        initial.insert(V(i), s.v)
        if not reinitialize or i == begin:
            initial.insert(B(i), bias(job, s))
        anchor = job.original[i] or earlier.get(i)
        if reinitialize and anchor is not None:
            # Keep the reference position and the IMU-aligned attitude.
            # Neither a velocity nor a nominal depth enters the final graph.
            priors += 1
            graph.add(g.PriorFactorPose3(X(i), pose(anchor.r, anchor.p),
                                       gauge_noise(anchor, job.gravity)))
            graph.add(g.PriorFactorConstantBias(
                B(begin), bias(job, anchor), sigmas(.15, .01)))
        elif anchor is not None:
            priors += 1
            # Published odometry may already drift by several centimeters
            # before tracking stops. The full graph can correct this drift.
            # Local and terminal fits keep the stronger boundary constraints.
            weight = 12. if full_online else (1. if job.original[i] is not None else 2.)
            graph.add(g.PriorFactorPose3(X(i), pose(anchor.r, anchor.p),
                                        sigmas(.0015*weight, .003*weight)))
            graph.add(g.PriorFactorVector(V(i), anchor.v, sigmas(.025*weight)))
            graph.add(g.PriorFactorConstantBias(
                B(i), bias(job, anchor), sigmas(.04*weight, .002*weight)))
        if i > begin:
            motion.add(graph, i-1, i, states[i-1], begin if reinitialize else None)
    if not priors:
        info["reason"] = "no_metric_anchor"
        return None, {}, info
    info["priors"] = priors
    noise = g.noiseModel.Robust.Create(
        g.noiseModel.mEstimator.Huber.Create(1.8), g.noiseModel.Isotropic.Sigma(2, .9))
    models = [calibration(c) for c in cameras]
    for k, x in enumerate(points):
        initial.insert(L(k), x)
    for i, side, uv, k, r, p in zip(px.frame, px.side, px.uv, group, local_r, local_p):
        model, factor = models[side]
        graph.add(factor(uv, noise, X(int(i)), L(int(k)), model, pose(r, p)))
    params = g.LevenbergMarquardtParams()
    params.setMaxIterations(40 if reinitialize else 10 if phase == "seed" else 15)
    params.setRelativeErrorTol(1.e-5)
    params.setDiagonalDamping(True)
    initial_error = graph.error(initial)
    optimizer = g.LevenbergMarquardtOptimizer(graph, initial, params)
    result = optimizer.optimize()
    cost = graph.error(result)
    if not np.isfinite([initial_error, cost]).all() or cost > initial_error + 1.e-7:
        info["reason"] = "objective_increased"
        return None, {}, info
    info.update(initial_cost=initial_error, final_cost=cost, iterations=optimizer.iterations())
    out = list(states)
    shifts, turns = [], []
    for i in range(begin, end):
        x, b = result.atPose3(X(i)), result.atConstantBias(B(begin if reinitialize else i))
        r, p = x.rotation().matrix(), x.translation()
        bg = np.linalg.solve(job.imu.response, b.gyroscope())
        ba, v = b.accelerometer(), result.atVector(V(i))
        if not np.isfinite(np.r_[p, v, bg, ba, r.ravel()]).all():
            info["reason"] = "non_finite_solution"
            return None, {}, info
        if job.original[i]:
            shifts.append(np.linalg.norm(p-job.original[i].p))
            turns.append(np.linalg.norm(log(job.original[i].r.T @ r)))
        out[i] = replace(states[i], r=r, p=p, v=v, bg=bg, ba=ba)
    if shifts:
        info["max_anchor_shift_cm"] = float(100*max(shifts))
        info["max_anchor_rotation_deg"] = float(np.rad2deg(max(turns)))
        if (max(shifts) > (.35 if full_online else .05) or
                max(turns) > (.14 if full_online else .03) or
                np.median(shifts) > (.09 if full_online else .01)):
            info["reason"] = "anchor_disagreement"
            return None, {}, info
    optimized = np.array([result.atPoint3(L(k)) for k in range(len(points))])
    support, errors = validation(cameras, out, px, local_r, local_p, optimized, group)
    info.update(inlier_pixels=sum(support.values()),
                supported_frames=sum(n >= 10 for n in support.values()))
    if sum(support.values()) < max(40, len(px.frame)*.60) or info["supported_frames"] < 2:
        info["reason"] = "pixel_validation"
        return None, {}, info
    info["median_pixel_error"] = float(np.median(errors))
    if phase == "revisit":
        residuals = errors[-info["revisit_pixels"]:]
        good = int((residuals < 2.5).sum())
        info["revisit_inliers"] = good
        if good < .6*len(residuals):
            info["reason"] = "revisit_validation"
            return None, {}, info
        info["revisit_median_px"] = float(np.median(residuals))
    info["accepted"] = True
    return out, support, info


def initialize(job, motion, cameras, states, pixels, lo, hi, history):
    """Grow long one-sided gaps out from observed image times in short blocks."""
    t = motion.t
    for start, stop in runs([job.original[i] is None for i in range(lo, hi)]):
        start, stop = start + lo, stop + lo
        if (start > lo and stop < hi) or stop-start < 6:
            continue
        direction = -1 if start == lo else 1
        anchor = stop if direction < 0 else start-1
        last = start if direction < 0 else stop-1
        if not lo <= anchor < hi:
            continue
        while anchor != last:
            edge = anchor + direction*min(abs(last-anchor), 6)
            trial = list(states)
            for i in range(anchor+direction, edge+direction, direction):
                trial[i] = job.imu.predict(trial[i-direction], t[i-direction], t[i], job.gravity)
            a, b = ((edge, min(hi, anchor+21)) if direction < 0 else
                    (max(lo, anchor-20), edge+1))
            anchors = {i: states[i] for i in range(a, b) if (i-anchor)*direction <= 0}
            out, _, info = solve(job, motion, cameras, trial, pixels, a, b, anchors,
                                 "seed", 5.)
            history.append(info)
            estimate = trial if out is None else out
            for i in range(anchor+direction, edge+direction, direction):
                states[i] = estimate[i]
            anchor = edge


def intervals(job, filled, scope):
    component = connected(job, filled)
    active = np.zeros(len(filled), dtype=bool)
    if scope == "all":
        active[:] = True
    else:
        for i, j in runs([s is None for s in job.original]):
            active[max(0, i-28):j+28] = True
    for block in np.unique(component[component >= 0]):
        for a, b in runs(active & (component == block)):
            if b-a < 3 or not any(job.original[a:b]):
                continue
            if scope == "all" or any(job.original[i] is None for i in range(a, b)):
                yield a, b


def check_gap_support(job, begin, end, support, info):
    """A few good pixels at one edge do not validate a long blind tail."""
    gaps = runs([job.original[i] is None for i in range(begin, end)])
    if not gaps:
        return True
    longest = 0
    minimum = 1.
    for a, b in gaps:
        a, b = a+begin, b+begin
        weak = [support.get(i, 0) < 10 for i in range(a, b)]
        for i in range(a, b):
            if weak[i-a] and job.imu.held_ns(job.time[i]+job.offset_ns):
                info.update(accepted=False, reason="unverified_boundary_pose", frame=i)
                return False
        minimum = min(minimum, 1.-sum(weak)/len(weak))
        for left, right in runs(weak):
            before = max(begin, a+left-1)
            after = min(end-1, a+right)
            longest = max(longest, int(job.time[after]-job.time[before]))
    info.update(longest_unsupported_s=longest*1e-9, min_gap_support_pct=100.*minimum)
    if minimum < .5 or longest > 500_000_000:
        reason = "no_visual_support_in_gap" if not minimum else "insufficient_gap_coverage"
        info.update(accepted=False, reason=reason)
        return False
    return True


def optimize(job, filled, scope, features, refit_tail_s=0., revisit_enabled=False,
             reinitialize=False):
    cv2.setNumThreads(1)
    first_pass = job
    seed = list(filled)
    if job.source == "local":
        if any(job.original):
            raise ValueError("Expected an empty first-pass trajectory")
        job = replace(job, original=[local_origin(job)] + [None]*(len(seed)-1))
        seed, _, _ = fill(job, None)
        reinitialize = True
    full_online = scope == "all" and job.source in ("online", "local")
    if reinitialize and (not full_online or refit_tail_s):
        raise ValueError("Reinitialization needs full online input without tail refitting")
    report = dict(scope=scope, accepted=0, windows=[], refit_tail_s=refit_tail_s,
                  revisit_inliers=0, optimized_frames=0,
                  revisit_requested=revisit_enabled, full_online=full_online,
                  reinitialize=reinitialize)
    boundary = tail_anchor(job, filled, refit_tail_s)
    if boundary:
        # A failed visual update can leave a string of drifting but still
        # published poses. Release their priors only inside the new solve.
        # Keep the first pass, the IMU-only solution and scoring masks intact.
        anchor, last = boundary
        job = replace(job, original=list(job.original))
        job.original[anchor+1:last+1] = [None]*(last-anchor)
        released = sum(s is not None for s in first_pass.original[anchor+1:last+1])
        report["released_tail"] = dict(anchor=anchor, last=last, frames=released)
        t = job.time + job.offset_ns
        component = connected(job, filled)
        for i in range(anchor+1, len(seed)):
            if component[i] != component[anchor]:
                break
            seed[i] = job.imu.predict(seed[i-1], t[i-1], t[i], job.gravity)
    spans = list(intervals(job, seed, scope))
    # A short or disconnected component can contain inertial estimates but
    # lack enough poses for BA. Do not mark it as validated by another window.
    skipped = np.array([s is not None and old is None
                        for s, old in zip(seed, first_pass.original)])
    for a, b in spans:
        skipped[a:b] = False
    for a, b in runs(skipped):
        report["windows"].append(dict(begin=a, end=b, accepted=False, passes=[],
                                      reason="insufficient_window"))
    report["requested"] = len(spans) + len(report["windows"])
    if not spans:
        report.update(status="rejected" if report["windows"] else "no_eligible_intervals")
        return filled, {}, report
    cameras = [Camera(job, 0, np.eye(4))]
    if job.info.get("mode") in ("stereo", "binocular"):
        cameras.append(Camera(job, 1, cameras[0].adjustment))
    report.update(cameras=len(cameras), features=features,
                  row_delay_s=[cam.delay for cam in cameras])
    motion = Motion(job)
    final, support = list(filled), {}
    for a, b in spans:
        history = []
        window = dict(begin=a, end=b, passes=history, accepted=False)
        report["windows"].append(window)
        initial = seed
        if reinitialize:
            ref = next(i for i in range(a, b) if job.original[i] is not None)
            window["bootstrap"] = dict(reference=ref)
            if job.source != "local":
                initial = propagate_reference(job, motion, seed, a, b, ref)
        pixels = track(job, initial, a, b, cameras, features, job.original[a] is None)
        if pixels is None:
            window["reason"] = "no_observations"
            continue
        fit = job
        if reinitialize:
            bootstrap = window["bootstrap"]
            states = initialize_from_flow(job, motion, cameras, initial, pixels, a, b, bootstrap)
            if states is None:
                window["reason"] = bootstrap["reason"]
                continue
            # Use a separate graph for each IMU component. The bias is shared
            # in this short recording, without the large damping from a chain
            # of nearly rigid bias increments during reinitialization.
            fit = replace(job, original=[None]*len(seed))
            fit.original[ref] = replace(job.original[ref], r=states[ref].r)
            bootstrap["shared_bias"] = True
        else:
            states = list(seed)
            initialize(job, motion, cameras, states, pixels, a, b, history)
        accepted, votes = None, {}
        # Retriangulate after the first solve, recompute per-row camera
        # transforms and tighten the outlier test before the final pass.
        thresholds = (5., 3., 2.5) if reinitialize else (4., 2.5)
        passes = [("joint", threshold) for threshold in thresholds]
        if revisit_enabled:
            # First-publication poses can have several cm of drift. Rebuild
            # 3D points and row transforms once after closing the loop. Each
            # pass starts with a fresh graph, so pixels are never counted twice.
            passes.extend([("revisit", 2.5)] * (2 if full_online else 1))
        for phase, threshold in passes:
            if phase == "revisit":
                if accepted is None:
                    break
                states = accepted
            candidate, counts, info = solve(fit, motion, cameras, states, pixels,
                                             a, b, {}, phase, threshold, full_online, reinitialize)
            history.append(info)
            if candidate is None:
                if accepted is None or phase == "revisit":
                    break
                # A tighter re-triangulation can fail even when the previous
                # graph was well supported. Verify loop pixels against that
                # solution. Never seed the next graph with a rejected result.
                states = accepted
                continue
            if (check_gap_support(fit, a, b, counts, info) and
                    (fit is first_pass or check_gap_support(first_pass, a, b, counts, info))):
                accepted, votes = candidate, counts
                window["accepted_pass"] = len(history)-1
            states = accepted if accepted is not None else candidate
        if accepted is None:
            window["reason"] = history[-1]["reason"]
            continue
        for i in range(a, b):
            s = accepted[i]
            if reinitialize or job.original[i] is None:
                n = votes.get(i, 0)
                s = replace(s, status="viba_visual" if n >= 10 else "viba_inertial",
                            observations=n)
                if first_pass.original[i] is not None:
                    s = replace(s, status="viba_refit", keyframe=first_pass.original[i].keyframe)
            final[i] = s
        support.update(votes)
        window["accepted"] = True
        report["accepted"] += 1
        report["optimized_frames"] += b-a
        chosen = history[window["accepted_pass"]]
        window["accepted_phase"] = chosen["phase"]
        report["revisit_inliers"] += chosen.get("revisit_inliers", 0)
    report["status"] = ("accepted" if report["accepted"] == report["requested"] else
                        "partial" if report["accepted"] else "rejected")
    return final, support, report
