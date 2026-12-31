"""Validate frozen camera geometry against a map made from cam0 and IMU alone.

The numerical mapper is optional. Replaying the acceptance test needs NumPy
and the saved scores only. No result from a free three-camera fit sets depth.
"""
import numpy as np


MAX_SCALE_SIGMA = .05
MIN_OBSERVATIONS = 100
MIN_POINTS = 20
MIN_FRAMES = 5


def _variants(active, trials, k):
    """Score each unique changed edge once, even for multi-edge controls."""
    variants = {"current": active[k]}
    for name, rig in trials.items():
        part = "+".join(key for key in name.split("+") if key.startswith(f"{k}."))
        if part:
            variants[part] = rig[k]
    return variants


def _summary(errors, ids, frames):
    if (len(ids) < MIN_OBSERVATIONS or len(np.unique(ids)) < MIN_POINTS or
            len(np.unique(frames)) < MIN_FRAMES):
        return dict(failure="insufficient_holdout_tracks")
    result = dict(count=len(ids), points=len(np.unique(ids)), frames=len(np.unique(frames)),
                  profiles={})
    for name, chord in errors.items():
        if not np.isfinite(chord).all() or len(chord) != len(ids):
            return dict(failure="invalid_projection")
        angles = 2.e3*np.arcsin(np.clip(chord*.5, 0., 1.))
        median, p90 = np.quantile(angles, [.5, .9])
        result["profiles"][name] = dict(median_mrad=float(median), p90_mrad=float(p90))
    return result


def _stereo(x, data, src, gyro, variants, *, track_rotation=False):
    """Compare secondary rays on exactly the same, independently mapped points."""
    from rig_window import secondary_sightings
    obs = secondary_sightings(data, src, gyro)
    xyz = obs.camera_points(x)[0]
    # Use the same depth interval as Sentinel's metric holdout. No hypothesis
    # participates in the association, depth bounds or subsampling.
    keep = (xyz[:, 2] > .12) & (np.linalg.norm(xyz, axis=1) < 4.)
    xyz, rays = xyz[keep], obs.bearing[keep]
    ids, frames = obs.point[keep], obs.frame[keep]
    return _stereo_profiles(xyz, rays, ids, frames, variants, track_rotation=track_rotation)


def _stereo_profiles(xyz, rays, ids, frames, variants, *, track_rotation=False):
    """Score multiple rotations/translations against one fixed primary map."""
    from rig_window import ba
    errors, scales = {}, {}
    for name, edge in variants.items():
        t = edge[:3, 3]
        q = rays @ edge[:3, :3].T
        errors[name] = np.linalg.norm(ba.unit(xyz-t)-q, axis=1)
        # Let P be the primary map point, q the measured secondary ray in
        # cam0 and B=(I-qq')t. For exact data (I-qq')P=B. Estimate the
        # inverse depth-scale ratio along B. Clip invalid depths as outliers.
        b = t-q*(q @ t)[:, None]
        ratio = np.sum(xyz*b, axis=1)/np.maximum(np.sum(b*b, axis=1), 1.e-12)
        scales[name] = -np.log(np.clip(ratio, .05, 20.))
    result = _summary(errors, ids, frames)
    if "failure" not in result:
        # One depth vote per landmark prevents a long close track from dominating.
        order = np.argsort(ids)
        boundaries = np.flatnonzero(np.diff(ids[order]))+1
        by_track, log_depth = {}, {}
        compare = any("1.direction" in name or "1.length" in name for name in variants)
        for name, scale in scales.items():
            logs = np.array([np.median(v) for v in np.split(scale[order], boundaries)])
            result["profiles"][name].update(bias_log=float(np.median(logs)),
                                            abs_log=float(np.median(np.abs(logs))))
            if track_rotation:
                log_depth[name] = logs
            if compare or track_rotation:
                angle = np.array([np.median(v) for v in np.split(errors[name][order], boundaries)])
                by_track[name] = (angle, np.abs(logs))
        if track_rotation:
            from rig_stereo import track_profiles
            when = np.array([np.median(v) for v in np.split(frames[order], boundaries)])
            result["tracks"] = track_profiles(by_track, log_depth, when)
        for name, (angle, depth) in by_track.items():
            keys = name.split("+")
            for key in ("1.direction", "1.length"):
                if key not in keys:
                    continue
                without = "+".join(k for k in keys if k != key) or "current"
                if without in by_track:
                    a, b = by_track[without]
                    result["profiles"][name].setdefault("paired", {})[key] = dict(
                        angle=int(np.sum(angle < a)), depth=int(np.sum(depth < b)))
    return result


def _upper(x, data, gyro, variants):
    """Upper tracks have no shared stereo IDs. Triangulate and predict disjoint rays."""
    from rig_window import ba, landmarks, split
    f, ids, dt, rays = split(data["obs2"])
    # The split depends only on track IDs and exposure order.
    order = np.lexsort((f, ids))
    rank = np.arange(len(ids))
    rank -= np.maximum.accumulate(np.where(np.r_[True, np.diff(ids[order]) != 0], rank, 0))
    test = np.empty(len(ids), bool)
    test[order] = rank % 3 == 1
    train = ~test
    labels, point = np.unique(ids, return_inverse=True)
    point = point.ravel()
    wi = x.wi[f] @ ba.exp((gyro[f]-x.gyro_bias)*dt[:, None])
    w0 = wi @ x.ip
    origin = x.position[f] + dt[:, None]*x.velocity[f] + wi @ x.tip
    errors = {}
    common = np.ones(len(labels), bool)
    for name, edge in variants.items():
        centres = origin + w0 @ edge[:3, 3]
        direction = ba.mul(w0 @ edge[:3, :3], rays)
        # Every track starts in the training set. Restrict all hypotheses to
        # the same triangulable tracks, using training rays alone.
        xyz, _, valid, _ = landmarks.triangulate(centres[train], direction[train], ids[train])
        common &= valid
        prediction = ba.unit(xyz[point[test]]-centres[test])
        errors[name] = np.linalg.norm(prediction-direction[test], axis=1)
    keep = common[point[test]]
    return _summary({k: e[keep] for k, e in errors.items()}, ids[test][keep], f[test][keep])


def evaluate(primary_init, data, active, trials, *, track_rotation=False):
    """One primary-only BA per validation window, shared across all controls."""
    from rig_window import ba, DegenerateGeometry
    initial, primary, imu, src = primary_init
    failures = (DegenerateGeometry, np.linalg.LinAlgError, FloatingPointError)
    try:
        x, stats = ba.refine_primary(initial, primary, imu)
    except failures as exc:
        return dict(failure=str(exc))
    sigma = stats["relative_scale_sigma"]
    if not np.isfinite(sigma) or sigma <= 0:
        return dict(failure="invalid_primary_scale")
    result = dict(scale_sigma=float(sigma))
    if sigma > MAX_SCALE_SIGMA:
        return result
    for k in (1, 2):
        variants = _variants(active, trials, k)
        if len(variants) == 1:
            continue
        try:
            if k == 1:
                result["1"] = _stereo(x, data, src, primary.gyro, variants, track_rotation=track_rotation)
            else:
                result["2"] = _upper(x, data, primary.gyro, variants)
        except failures as exc:
            result[str(k)] = dict(failure=str(exc))
    return result


def _improves(before, after, gain):
    return (before["median_mrad"] > 0 and
            after["median_mrad"] <= before["median_mrad"]*(1.-gain) and
            after["p90_mrad"] <= before["p90_mrad"])


def assess(report, keys, centres, summary, active, gain_pct):
    """A three-camera cost reduction cannot override a weak independent metric map."""
    if not report or "failure" in report:
        return "missing_primary_map"
    sigma = report["scale_sigma"]
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid primary scale uncertainty")
    if sigma > MAX_SCALE_SIGMA:
        return "weak_primary_scale"
    gain = gain_pct*.01
    for k in ("1", "2"):
        group = [key for key in keys if key.startswith(k+".")]
        if not group:
            continue
        edge = report.get(k)
        if (not edge or "failure" in edge or edge["count"] < MIN_OBSERVATIONS or
                edge["points"] < MIN_POINTS or edge["frames"] < MIN_FRAMES):
            return "weak_holdout_tracks"
        profiles = edge["profiles"]
        name = "+".join(group)
        if name not in profiles or "current" not in profiles:
            return "missing_holdout_control"
        old, new = profiles["current"], profiles[name]
        for v in profiles.values():
            if (not np.isfinite([v["median_mrad"], v["p90_mrad"]]).all() or
                    not 0 <= v["median_mrad"] <= v["p90_mrad"] or
                    (k == "1" and (not np.isfinite([v["bias_log"], v["abs_log"]]).all()
                                   or v["abs_log"] < 0))):
                raise ValueError("Invalid independent camera errors")
        if not _improves(old, new, gain):
            return "holdout_projection"
        if k == "1" and (abs(new["bias_log"]) > abs(old["bias_log"])+sigma or
                         new["abs_log"] > old["abs_log"]+sigma):
            return "holdout_depth_regression"
        length = k+".length"
        if length not in group:
            continue
        # Compare to the same pose *without* the radial step, and propagate
        # the metric uncertainty of the primary map into baseline millimetres.
        fixed = "+".join(key for key in group if key != length) or "current"
        r_mm = 1000*np.linalg.norm(active[int(k), :3, 3])
        resolution = np.hypot(summary[length]["uncertainty"], sigma*r_mm)
        if abs(centres[length][0]) <= resolution:
            return "unresolved_length"
        if fixed not in profiles or not _improves(profiles[fixed], new, gain):
            return "holdout_length_control"
        if k == "1" and new["abs_log"] >= profiles[fixed]["abs_log"]:
            return "holdout_length_depth"
    return None


def baseline_evidence(report, keys, changes, before, after, gain_pct):
    """Optional targeted evidence for the main baseline, including leave-one-out tests.

    Length is weakly visible in image residuals after pose and point adjustment.
    Check the scale-bearing IMU term and independent metric depth. For direction,
    check the two cameras sharing the measured landmarks. A targeted score never
    excuses an increased total loss, a sensor regression or an unsupported axis.
    """
    if (not changes or not set(changes) <= {"1.direction", "1.length"} or
            not report or "1" not in report or "profiles" not in report["1"]):
        return None
    old, new = np.asarray(before), np.asarray(after)
    if new.sum() >= old.sum() or np.any(new[:4] > 1.05*old[:4]):
        return None
    edge = report["1"]
    names = [k for k in keys if k.startswith("1.")]
    trial = edge["profiles"].get("+".join(names))
    if trial is None or "paired" not in trial:
        return None
    results = {}
    for key in changes:
        without = "+".join(k for k in names if k != key) or "current"
        fixed = edge["profiles"].get(without)
        pairs = trial["paired"].get(key)
        if not fixed or not pairs or not _improves(fixed, trial, gain_pct*.01):
            return None
        if trial["p90_mrad"] > fixed["p90_mrad"]*(1.-gain_pct*.01):
            return None
        if key == "1.length":
            sigma = report["scale_sigma"]
            if (fixed["abs_log"]-trial["abs_log"] <= sigma or
                    abs(fixed["bias_log"])-abs(trial["bias_log"]) <= sigma):
                return None
            a, b, support = old[3], new[3], pairs["depth"]
        else:
            a, b, support = old[:2].sum(), new[:2].sum(), pairs["angle"]
        if not 3*edge["points"] <= 4*support <= 4*edge["points"] or a <= 0:
            return None
        gain = float(100.*(1.-b/a))
        if gain < gain_pct:
            return None
        results[key] = dict(gain_pct=gain, support=support, points=edge["points"])
    return results
