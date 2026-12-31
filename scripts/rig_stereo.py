"""Opt-in recovery of a faulty secondary-to-primary camera rotation.

Only the primary IMU transform, calibrated stereo translation and measured
bearings enter the coarse fit. A stale secondary rotation must not decide
which tracks survive. Angles in reports are in degrees.
"""
import numpy as np
from scipy.spatial.transform import Rotation

KEY = "1.rotation"
MAX_DEG = 6.
MIN_AXIS_DEG = .35
MAX_DISAGREEMENT_DEG = .25
MIN_GAIN_PCT = 15.


def pairs(data, active):
    """Join the validated observations by track and exposure, before VI filtering."""
    a, b = data["obs0"], data["obs1"]

    def key(rows):
        return rows[:, 1].astype(np.int64)*len(data["t"]) + rows[:, 0].astype(np.int64)

    order = np.argsort(key(a))
    left = a[order[np.searchsorted(key(a)[order], key(b))]]
    frame = b[:, 0].astype(int)
    r0, t0 = active[0, :3, :3], active[0, :3, 3]
    baseline = active[1, :3, 3]
    # Express the earlier ray and the IMU lever arm at the secondary row time.
    # Unknown linear velocity during this short interval is left to the VI fit.
    rate = np.column_stack([np.interp(data["t"], data["raw_t"], v) for v in data["gyro"].T])
    inverse = Rotation.from_rotvec((left[:, 2]-b[:, 2])[:, None]*(rate[frame] @ r0))
    lever = r0.T @ t0
    ray = inverse.apply(left[:, 3:])
    normal = np.cross(ray, baseline + lever - inverse.apply(lever))
    size = np.linalg.norm(normal, axis=1)
    keep = size > max(.001, .3*np.linalg.norm(baseline))
    return (normal[keep]/size[keep, None], b[keep, 3:], b[keep, 1].astype(int),
            frame[keep], ray[keep])


def _errors(matches, rotation):
    normal, rays = matches[:2]
    sine = np.sum((rays @ rotation.T)*normal, axis=1)
    return np.rad2deg(np.arcsin(np.clip(abs(sine), 0., 1.)))


def _by_track(errors, ids):
    order = np.argsort(ids)
    cuts = np.flatnonzero(np.diff(ids[order]))+1
    return np.array([np.median(x) for x in np.split(errors[order], cuts)])


def estimate(matches):
    """Graduated Cauchy IRLS on SO(3), with a unit weight budget per landmark."""
    normal, rays, ids, frames, left = matches
    labels, index, counts = np.unique(ids, return_inverse=True, return_counts=True)
    if len(ids) < 120 or len(labels) < 40 or len(np.unique(frames)) < 12:
        raise ValueError("weak_epipolar_support")
    weights = 1./counts[index.ravel()]
    # The initial alignment neglects disparity only for the first iterate.
    # The subsequent epipolar cost eliminates the unknown depths.
    rotation = Rotation.align_vectors(left, rays, weights=weights)[0].as_matrix()
    for scale in (2., 1., .5, .3, .23, .18) + (.16,)*18:
        plane = normal @ rotation
        jac = np.cross(rays, plane)
        residual = np.sum(rays*plane, axis=1)
        w = weights/(1.+(residual/np.deg2rad(scale))**2)
        h = jac.T @ (w[:, None]*jac)
        eig = np.linalg.eigvalsh(h)
        if eig[0] < 1.e-7 or eig[-1] > 80.*eig[0]:
            raise ValueError("weak_epipolar_geometry")
        step = np.linalg.solve(h, -jac.T @ (w*residual))
        rotation = rotation @ Rotation.from_rotvec(step).as_matrix()
        if scale == .16 and np.linalg.norm(step) < 1.e-6:
            break
    if np.linalg.norm(step) > 2.e-5:
        raise ValueError("epipolar_iteration_limit")
    median, tail = np.quantile(_by_track(_errors(matches, rotation), ids), [.5, .9])
    if median > .25 or tail > 1.:
        raise ValueError("epipolar_outliers")
    return rotation, dict(points=len(labels), median_deg=float(median), p90_deg=float(tail),
                          condition=float(eig[-1]/eig[0]))


def free_fit(data, active, noise, primary):
    """Keep all 18 calibration coordinates free, centred at the bearing-only seed."""
    import rig_window as rw

    try:
        rotation, summary = estimate(pairs(data, active))
    except ValueError as exc:
        raise rw.DegenerateGeometry(str(exc)) from exc
    seed = active.copy()
    seed[1, :3, :3] = rotation
    initial = rw.initialize(data, seed, noise, primary_init=primary)
    result = rw.optimize(initial, seed, iterations=32)
    return dict(result, seed=rotation.tolist(), epipolar=summary)


def axes(observations, config):
    """Mask a coordinate unless the VI and fixed-baseline medians both support it.

    The two fits share pixels. Their agreement is a veto, never a second vote.
    The floor limits persistent cross-axis offsets that a small MAD cannot detect.
    """
    joint = np.array([o["value"] for o in observations])
    direct = np.array([o["epipolar"] for o in observations])
    centre = np.median(joint, axis=0)
    other = np.median(direct, axis=0)
    floor = max(MIN_AXIS_DEG, config["minimum"]["rotation"])
    agree = np.minimum(abs(centre), abs(other)) >= floor
    agree &= abs(centre-other) <= MAX_DISAGREEMENT_DEG
    agree &= (joint*centre > 0).mean(axis=0) >= .75
    agree &= (direct*centre > 0).mean(axis=0) >= .75
    scatter = np.median(abs(direct-other), axis=0)
    agree &= scatter <= .16
    diagnostics = dict(joint_deg=centre.tolist(), epipolar_deg=other.tolist(),
                       epipolar_mad=scatter.tolist(), axis_floor_deg=floor,
                       axes=[name for name, ok in zip("xyz", agree) if ok])
    return agree, diagnostics


def compare(data, active, trial):
    """Future stereo observations. Both hypotheses use exactly the same IDs."""
    matches = pairs(data, active)
    ids, frames = matches[2:4]
    result = dict(count=len(ids), points=len(np.unique(ids)), frames=len(np.unique(frames)))
    if result["count"] < 120 or result["points"] < 40 or result["frames"] < 12:
        return result
    by_track = []
    for name, rig in (("current", active), ("candidate", trial)):
        errors = _by_track(_errors(matches, rig[1, :3, :3]), ids)
        median, tail = np.quantile(errors, [.5, .9])
        result[name] = dict(median_deg=float(median), p90_deg=float(tail))
        by_track.append(errors)
    result["improved"] = int(np.sum(by_track[1] < by_track[0]))
    return result


def track_profiles(by_track, log_depth, when):
    """Pair landmark medians instead of giving a long observation track more votes.

    A near-zero signed depth bias may arise from cancellation. Quantify sensitivity
    of the *difference* in signed-bias magnitudes to six time-ordered track groups.
    """
    old_angle, old_depth = by_track["current"]
    new_angle, new_depth = by_track[KEY]
    result = dict(angle_wins=int(np.sum(new_angle < old_angle)),
                  depth_wins=int(np.sum(new_depth < old_depth)))
    for name, (chord, depth) in by_track.items():
        angle = 2.e3*np.arcsin(np.clip(chord*.5, 0., 1.))
        median, tail = np.quantile(angle, [.5, .9])
        result[name] = dict(median_mrad=float(median), p90_mrad=float(tail),
                            p90_abs_log=float(np.quantile(depth, .9)))

    def change(indices):
        return abs(np.median(log_depth[KEY][indices]))-abs(np.median(log_depth["current"][indices]))

    all_ids = np.arange(len(when))
    difference = change(all_ids)
    groups = np.array_split(np.argsort(when, kind="stable"), 6)
    result["bias_influence"] = float(max(abs(change(np.delete(all_ids, g))-difference) for g in groups))
    return result


def _metric(report, centres, summary, config, active, direct_gain):
    import rig_holdout

    reason = rig_holdout.assess(report, [KEY], centres, summary, active, max(5., config["gain_pct"]))
    if reason and reason != "holdout_depth_regression":
        return dict(reason=reason)
    edge = report["1"]
    tracks = edge.get("tracks")
    if not tracks:
        return dict(reason="missing_track_profiles")
    count = edge["points"]
    old, new = tracks["current"], tracks[KEY]
    before, after = edge["profiles"]["current"], edge["profiles"][KEY]
    for row in (old, new):
        if (not np.isfinite([row["median_mrad"], row["p90_mrad"], row["p90_abs_log"]]).all()
                or not 0. <= row["median_mrad"] <= row["p90_mrad"] <= 1000.*np.pi
                or row["p90_abs_log"] < 0.):
            raise ValueError("Invalid primary track residuals")
    influence = tracks["bias_influence"]
    if (not np.isfinite(influence) or influence < 0. or count > edge["count"]
            or any(not 0 <= tracks[k] <= count for k in ("angle_wins", "depth_wins"))):
        raise ValueError("Invalid primary track support")
    gain = 100.*(1.-new["median_mrad"]/old["median_mrad"]) if old["median_mrad"] > 0 else 0.
    score = dict(metric_gain_pct=float(gain), reason=reason)
    if (gain < max(MIN_GAIN_PCT, config["gain_pct"]) or new["p90_mrad"] > old["p90_mrad"]
            or tracks["angle_wins"] < .6*count):
        score["reason"] = "weak_track_gain"
    elif after["median_mrad"] > 10. or after["p90_mrad"] > 25.:
        score["reason"] = "large_holdout_residual"
    elif reason == "holdout_depth_regression":
        # Only the signed statistic may receive a bounded uncertainty allowance.
        # A regression in absolute depth, its tail or a majority of tracks vetoes it.
        sigma = report["scale_sigma"]
        tolerance = float(np.hypot(sigma, min(sigma, influence)))
        if (min(gain, direct_gain) >= 50. and after["abs_log"] < before["abs_log"]
                and new["p90_abs_log"] < old["p90_abs_log"] and 2*tracks["depth_wins"] > count
                and abs(after["bias_log"]) <= abs(before["bias_log"])+tolerance):
            score.update(reason=None, bias_tolerance=tolerance)
    if not score["reason"]:
        score["gain_pct"] = min(direct_gain, gain)
    return score


def assess(centres, check, summary, config, active):
    """Require both disparity-free and metric improvement on unseen windows."""
    from rig_statistics import PLATEAU

    if set(centres) != {KEY}:
        raise ValueError("Only the secondary rotation can be recovered")
    if "epipolar" not in check:
        return {}
    if "sample" not in check or "current" in check or "trials" in check:
        raise ValueError("Invalid stereo recovery check")
    report = check["epipolar"]
    gain = max(config["gain_pct"], MIN_GAIN_PCT)
    stats = summary[KEY]
    if (not stats["ready"] or np.linalg.norm(np.subtract(stats["centre"], centres[KEY])) > PLATEAU["rotation"]):
        return {KEY: dict(reason="median_changed")}
    # A large improvement about one axis cannot justify a different axis.
    # In the shared tangent chart the frozen value must be closer than zero
    # to both new estimates for each nonzero coordinate.
    measured = check["sample"]["values"].get(KEY)
    step = np.asarray(centres[KEY])
    if not measured or any(np.any((step != 0) & (step*(2.*np.asarray(measured[field])-step) <= 0.))
                           for field in ("value", "epipolar")):
        return {KEY: dict(reason="unsupported_axis")}
    if report["count"] < 120 or report["points"] < 40 or report["frames"] < 12:
        return {KEY: dict(reason="weak_epipolar_support")}
    before, after = report["current"], report["candidate"]
    for row in (before, after):
        if (not np.isfinite([row["median_deg"], row["p90_deg"]]).all()
                or not 0 <= row["median_deg"] <= row["p90_deg"] <= 90.):
            raise ValueError("Invalid epipolar errors")
    if (not 0 <= report["improved"] <= report["points"] <= report["count"] or
            report["frames"] > config["window_frames"]):
        raise ValueError("Invalid epipolar support")
    old = before["median_deg"]
    direct_gain = 100.*(1.-after["median_deg"]/old) if old > 0 else 0.
    score = dict(epipolar_gain_pct=direct_gain, reason=None)
    if (direct_gain < gain or after["p90_deg"] > before["p90_deg"] or
            after["median_deg"] > .35 or after["p90_deg"] > 1.25 or
            report["improved"] < .6*report["points"]):
        score["reason"] = "epipolar_regression"
    else:
        score.update(_metric(check.get("holdout"), centres, summary, config, active, direct_gain))
    return {KEY: score}


def solve(data, active, noise, trials):
    """Profile a frozen correction directly, even if the old VI geometry would diverge."""
    import rig_holdout
    import rig_window as rw
    from rig_gates import solution_gate

    try:
        primary = rw.primary_problem(data, active, noise)
        row = free_fit(data, active, noise, primary)
        reason = solution_gate(row)
        if reason:
            return dict(failure=reason)
        if trials:
            row["epipolar_check"] = compare(data, active, trials[KEY])
            row["holdout"] = rig_holdout.evaluate(primary, data, active, trials, track_rotation=True)
        return row
    except (rw.DegenerateGeometry, np.linalg.LinAlgError, FloatingPointError) as exc:
        return dict(failure=str(exc))
