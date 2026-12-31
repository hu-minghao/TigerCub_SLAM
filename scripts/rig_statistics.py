"""Robust window statistics for the two iSuit camera baselines.

Each measurement is expressed in the tangent space of ONE active version.
Rotations use local rotation vectors in degrees. The other coordinates are
tangential distances on the baseline sphere and signed radial changes in mm.
"""
import numpy as np
from scipy.spatial.transform import Rotation

import rig_stereo
from rig_components import KEYS, LIMITS, distance, length_in_range, policy, radius


# Maximum median radial deviation and maximum drift of successive medians.
# The angular thresholds are in degrees, both translation thresholds in mm.
SPREAD = {"rotation": .16, "direction": 1., "length": .8}
PLATEAU = {"rotation": .04, "direction": .35, "length": .25}
HISTORY_NS = 600_000_000_000
BLOCK = 3


def rolling_policy(components="1.rotation", fit_windows=12, wins=3, gain_pct=5.,
                   window_frames=60, history_windows=None, stable_windows=3,
                   min_rotation_deg=.15, min_direction_mm=.5, min_length_mm=.5,
                   allow_motion_pause=False, baseline_test="joint", stereo_recovery=False):
    """Validate and serialize all tunable decisions, including the write mask."""
    config = policy(components, fit_windows, wins, gain_pct)
    if type(stereo_recovery) is not bool:
        raise ValueError("Invalid stereo recovery option")
    if stereo_recovery:
        if (config["enabled"] not in ([], [rig_stereo.KEY]) or fit_windows < 12 or wins < 3
                or baseline_test != "joint"):
            raise ValueError("Stereo recovery requires 1.rotation or none, at least 12 fits, "
                             "3 checks and no baseline test override")
        config["stereo_recovery"] = True
    if type(allow_motion_pause) is not bool or (allow_motion_pause and gain_pct >= 50.):
        raise ValueError("Motion pause validation requires a gain below 50 percent")
    if allow_motion_pause:
        config["allow_motion_pause"] = True
    if baseline_test not in ("joint", "metric"):
        raise ValueError("Expected joint or metric baseline validation")
    if baseline_test != "joint":
        config["baseline_test"] = baseline_test
    if history_windows is None:
        history_windows = 2*fit_windows
    if type(window_frames) is not int or not 38 <= window_frames <= 90:
        raise ValueError("Expected 38..90 retained images per camera at 15 Hz")
    if type(history_windows) is not int or not fit_windows <= history_windows <= 96:
        raise ValueError("History must cover the minimum fit count and at most 96 windows")
    if type(stable_windows) is not int or not 2 <= stable_windows <= 8:
        raise ValueError("Expected 2..8 successive median estimates")
    minimum = dict(rotation=min_rotation_deg, direction=min_direction_mm, length=min_length_mm)
    for kind, value in minimum.items():
        limit = rig_stereo.MAX_DEG if stereo_recovery and kind == "rotation" else LIMITS[kind][2]
        if not 0 < value <= limit:
            raise ValueError(f"Invalid minimum change for {kind}")
    validation = "stereo_primary" if stereo_recovery else "primary_vi"
    return dict(config, method="median", validation=validation, window_frames=window_frames,
                history_windows=history_windows, stable_windows=stable_windows, minimum=minimum)


def check_policy(config):
    minimum = config["minimum"]
    expected = rolling_policy(",".join(config["enabled"]) or "none", config["fit_windows"],
                              config["wins"], config["gain_pct"], config["window_frames"],
                              config["history_windows"], config["stable_windows"],
                              minimum["rotation"], minimum["direction"], minimum["length"],
                              config.get("allow_motion_pause", False), config.get("baseline_test", "joint"),
                              config.get("stereo_recovery", False))
    if config != expected:
        raise ValueError("Invalid rolling calibration policy")


def geometric_median(points):
    """L1 centre in a common local chart, without an Euler angle or quaternion mean."""
    points = np.asarray(points, dtype=float)
    if points.shape[1] == 1:
        return np.median(points, axis=0)
    if len(points) <= 2:
        return np.mean(points, axis=0)
    # Smoothed Weiszfeld iteration. The floor also handles repeated solutions.
    centre = np.median(points, axis=0)
    for _ in range(80):
        dist = np.linalg.norm(points-centre, axis=1)
        weights = 1./np.maximum(dist, 1.e-7)
        next_centre = weights @ points/weights.sum()
        if np.linalg.norm(next_centre-centre) < 1.e-7:
            return next_centre
        centre = next_centre
    return centre


def chart(active, delta, k):
    """Extract the three independent measurements and local uncertainty projections."""
    i = 6*k
    rot = Rotation.from_rotvec(delta[i:i+3]).as_rotvec()
    # Do not interpret estimates near the rotation or sphere cut locus.
    if np.linalg.norm(rot) < np.pi/2:
        yield "rotation", np.rad2deg(rot), i, np.rad2deg(np.eye(3))
    t = active[k, :3, 3]
    v = t + delta[i+3:i+6]
    r = radius(t)
    length = np.linalg.norm(v)
    if length < 1.e-6 or t @ v <= 0:
        return
    u, w = t/r, v/length
    orthogonal = w - (u @ w)*u
    sin_angle = np.linalg.norm(orthogonal)
    angle = np.arctan2(sin_angle, u @ w)
    tangent = orthogonal*(angle/sin_angle if sin_angle > 1.e-12 else 1.)
    direction_jac = (1000*r/length)*(np.eye(3)-np.outer(w, w))
    yield "direction", 1000*r*tangent, i+3, direction_jac
    yield "length", np.array([1000*(length-r)]), i+3, 1000*w[None, :]


def measurement(row, active, span):
    """One full 18D fit casts at most one vote per component, regardless of pixel count.

    Test the data-only Schur complement for null directions before computing
    marginal noise and sensitivity to the single-window regularization.
    """
    h = np.asarray(row["info"])
    dx = np.asarray(row["delta"])
    b = np.asarray(row["rhs"])
    if (h.shape != (18, 18) or dx.shape != (18,) or b.shape != (18,) or
            not np.isfinite(dx).all()):
        raise ValueError("Invalid full rig fit")
    eig, vectors = np.linalg.eigh(h)
    good = eig > max(1.e-6, eig[-1]*1.e-12)
    cov = (vectors[:, good]/eig[good]) @ vectors[:, good].T
    # Size of the data-only Newton correction at the regularized solution.
    correction = cov @ (b-h @ dx)
    values = {}
    for k in (1, 2):
        for kind, value, i, jac in chart(active, dx, k):
            if np.linalg.norm(jac @ vectors[i:i+3, ~good]) > 1.e-7*np.linalg.norm(jac):
                continue
            variance = jac @ cov[i:i+3, i:i+3] @ jac.T
            sigma = float(np.sqrt(max(0., np.linalg.eigvalsh(variance)[-1])))
            pull = float(np.linalg.norm(jac @ correction[i:i+3]))
            if np.isfinite([sigma, pull]).all():
                values[f"{k}.{kind}"] = dict(value=value.tolist(), sigma=sigma, pull=pull)
    if "seed" in row and rig_stereo.KEY in values:
        # The free solver used an epipolar seed. Bring both rotations back
        # to the tangent frame of this active version before pooling windows.
        point = values[rig_stereo.KEY]
        seed = Rotation.from_matrix(active[1, :3, :3].T @ np.asarray(row["seed"]))
        refined = seed * Rotation.from_rotvec(dx[6:9])
        point.update(value=np.rad2deg(refined.as_rotvec()).tolist(),
                     epipolar=np.rad2deg(seed.as_rotvec()).tolist())
    return dict(**span, values=values)


def compose(active, centres, keys):
    """Apply any subset exactly once, preserving every unselected component."""
    moved = active.copy()
    for k in (1, 2):
        rotation, direction, length = [f"{k}.{x}" for x in ("rotation", "direction", "length")]
        if rotation in keys:
            dr = Rotation.from_rotvec(np.deg2rad(centres[rotation])).as_matrix()
            moved[k, :3, :3] = active[k, :3, :3] @ dr
        if direction not in keys and length not in keys:
            continue
        t = active[k, :3, 3]
        r = radius(t)
        u = t/r
        if direction in keys:
            tangent = np.asarray(centres[direction])/(1000*r)
            tangent = tangent-(tangent @ u)*u
            angle = np.linalg.norm(tangent)
            u = np.cos(angle)*u + np.sinc(angle/np.pi)*tangent
            u = u/np.linalg.norm(u)
        if length in keys:
            r += centres[length][0]*.001
        if r < 1.e-6:
            raise ValueError("Nonpositive proposed camera baseline")
        moved[k, :3, 3] = r*u
    return moved


def history_after(history, sample, now, config):
    """Retain enough independent samples to recompute the last K rolling medians."""
    capacity = config["history_windows"] + config["stable_windows"] - 1
    history = [s for s in history if now-s["start_ns"] <= HISTORY_NS]
    if sample is not None:
        history.append(sample)
    return history[-capacity:]


def _observations(history, key, kind):
    # A flat, prior-dominated estimate is not a precise observation.
    limit = LIMITS[kind][0]
    result = []
    for record in history:
        item = record["values"].get(key)
        if item and item["sigma"] <= 3.*limit and item["pull"] <= 2.*limit:
            result.append(item)
    return result


def _block_uncertainty(points, centre, mad, observations):
    """Conservative diagnostic in physical units. No Gaussian coverage claim."""
    n = max(1, len(points)//BLOCK)
    shifts = []
    if n > 1:
        for block in np.array_split(np.arange(len(points)), n):
            other = geometric_median(np.delete(points, block, axis=0))
            shifts.append(np.linalg.norm(other-centre))
    influence = float(max(shifts, default=0.))
    noise = float(np.median([r["sigma"] for r in observations]))
    pull = float(np.median([r["pull"] for r in observations]))
    uncertainty = max(1.4826*mad/np.sqrt(n), noise/np.sqrt(n), influence, pull)
    return dict(blocks=n, influence=influence, noise=noise, prior_pull=pull,
                uncertainty=float(uncertainty))


def _component(history, key, active, factory, config):
    k, kind = key.split(".")
    k = int(k)
    width, required = config["history_windows"], config["fit_windows"]
    latest = history[-width:]
    obs = _observations(latest, key, kind)
    count = len(obs)
    result = dict(samples=count, total=len(latest), ready=False, confidence="collecting")
    if not obs:
        return dict(result, reasons=["unobservable"])
    points = np.array([o["value"] for o in obs])
    recovery = config.get("stereo_recovery") and key == rig_stereo.KEY
    if recovery:
        mask, diagnostics = rig_stereo.axes(obs, config)
        result.update(diagnostics)
        points *= mask
    centre = geometric_median(points)
    step = float(np.linalg.norm(centre))
    residual = np.linalg.norm(points-centre, axis=1)
    mad = float(np.median(residual))
    result.update(centre=centre.tolist(), step=step, mad=mad)
    if count < required:
        return dict(result, reasons=["collecting" if len(latest) < required else "unobservable"])

    max_sigma, max_split, max_step, max_drift = LIMITS[kind]
    if recovery:
        max_step = max_drift = rig_stereo.MAX_DEG
    plateau = PLATEAU[kind]
    bound = min(2.*SPREAD[kind], max(plateau, 3.*mad))
    inliers = int(np.sum(residual <= bound))
    support = int(np.sum(points @ centre > 0))
    halves = np.array_split(points, 2)
    split = float(np.linalg.norm(geometric_median(halves[0])-geometric_median(halves[1])))
    recent = float(np.linalg.norm(geometric_median(points[-BLOCK:])-centre))
    # Every shift in the plateau must have a *new* informative observation.
    trace = []
    for j in range(config["stable_windows"]):
        past = history[:len(history)-j]
        if not past or not _observations(past[-1:], key, kind):
            break
        group = _observations(past[-width:], key, kind)
        if len(group) < required:
            break
        values = np.array([r["value"] for r in group])
        if recovery:
            prior_mask, _ = rig_stereo.axes(group, config)
            values *= prior_mask
        trace.append(geometric_median(values))
    drift = float(np.max(np.linalg.norm(np.asarray(trace)-centre, axis=1))) if trace else None
    result.update(_block_uncertainty(points, centre, mad, obs))
    uncertainty = result["uncertainty"]
    threshold = max(config["minimum"][kind], 3.*uncertainty)
    result.update(inliers=inliers, support=support, split=split, recent=recent, trace=len(trace),
                  median_drift=drift, threshold=threshold)
    reasons = []
    if recovery and not mask.any():
        reasons.append("no_supported_axis")
    if count*4 < 3*len(latest) or not trace:
        reasons.append("weak_support")
    if mad > SPREAD[kind] or 4*inliers < 3*count:
        reasons.append("scattered")
    if split > max_split or recent > max_split:
        reasons.append("temporal_drift")
    if uncertainty > max_sigma:
        reasons.append("uncertain")
    stable = len(trace) == config["stable_windows"] and drift <= plateau
    precise = (result["blocks"] >= 4 and uncertainty <= max_sigma/3 and
               mad <= SPREAD[kind]/2 and max(split, recent) <= max_split/2 and 6*inliers >= 5*count)
    if not (stable or precise):
        reasons.append("waiting_for_plateau")
    result["confidence"] = "low" if reasons else ("high" if precise else "stable")
    # Statistical stability and permission to move the current rig are separate.
    if step < config["minimum"][kind]:
        reasons.append("near_current")
    elif step <= 3.*uncertainty or 4*support < 3*count:
        reasons.append("not_distinct")
    if step > max_step or (recovery and np.linalg.norm(result["joint_deg"]) > max_step):
        reasons.append("large_step")
    else:
        trial = compose(active, {key: centre}, [key])
        result["factory_drift"] = distance(factory[k], trial[k], kind)
        if result["factory_drift"] > max_drift:
            reasons.append("cumulative_limit")
        if kind == "length" and not length_in_range(k, radius(trial[k, :3, 3])):
            reasons.append("invalid_length")
    return dict(result, reasons=reasons, ready=not reasons)


def statistics(history, active, factory, config):
    return {k: _component(history, k, active, factory, config) for k in KEYS}
