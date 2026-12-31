"""Shared physical component definitions and the first online calibration policy."""
import numpy as np
from scipy.spatial.transform import Rotation

from rig_calibration import combine
from rig_observations import change


KINDS = ("rotation", "direction", "length")
KEYS = tuple(f"{k}.{kind}" for k in (1, 2) for kind in KINDS)
# Units: degrees for rotation, mm along the baseline sphere for direction,
# mm along its radius for length. Columns: sigma, split, step, factory drift.
LIMITS = {"rotation": (.12, .15, .8, 1.),
          "direction": (.8, 1.25, 3.5, 5.),
          "length": (.6, .75, 2., 3.)}


def policy(components="1.rotation", fit_windows=8, wins=3, gain_pct=5.):
    """Bare component names select both cameras. 'none' runs a shadow policy."""
    enabled = set()
    if components != "none":
        for item in components.split(","):
            if item in KINDS:
                enabled.update(k for k in KEYS if k.endswith("." + item))
            elif item in KEYS:
                enabled.add(item)
            else:
                raise ValueError("Expected rotation,direction,length, e.g. 1.rotation,2.direction or none")
    if (type(fit_windows) is not int or not 6 <= fit_windows <= 48 or type(wins) is not int
            or not 2 <= wins <= 12 or not 0 < gain_pct < 100):
        raise ValueError("Expected 6..48 fit windows, 2..12 wins and a positive gain below 100%")
    return dict(enabled=sorted(enabled), fit_windows=fit_windows, wins=wins, gain_pct=float(gain_pct))


def radius(t):
    length = np.linalg.norm(t)
    if not np.isfinite(length) or length < 1.e-6:
        raise ValueError("Invalid baseline")
    return length


def length_in_range(k, metres):
    """iSuit V3 fail limits from Sentinel, also checked on solver-free hosts."""
    nominal, limit = (45., .15) if k == 1 else (34.22, .25)
    return abs(1000*metres/nominal-1.) <= limit


def single(active, target, key):
    """Apply exactly one degree-of-freedom group to the current calibration."""
    camera, kind = key.split(".")
    k = int(camera)
    if key not in KEYS:
        raise ValueError("Unknown camera component")
    new = active.copy()
    t = active[k, :3, 3]
    v = target[k, :3, 3]
    if kind == "rotation":
        new[k, :3, :3] = target[k, :3, :3]
    elif kind == "direction":
        new[k, :3, 3] = v * (radius(t)/radius(v))
    else:
        new[k, :3, 3] = t * (radius(v)/radius(t))
    return new


def distance(a, b, kind):
    if kind == "rotation":
        rot = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3])
        return float(np.rad2deg(rot.magnitude()))
    t, v = a[:3, 3], b[:3, 3]
    if kind == "direction":
        angle = np.arctan2(np.linalg.norm(np.cross(t, v)), t @ v)
        return float(1000*radius(t)*angle)
    return float(1000*abs(radius(t)-radius(v)))


def uncertainty(cov, k, kind, active, target):
    i = 6*k
    if kind == "rotation":
        return float(np.rad2deg(np.sqrt(np.linalg.eigvalsh(cov[i:i+3, i:i+3])[-1])))
    # Marginal covariance after eliminating all other variables, including T_I0.
    block = cov[i+3:i+6, i+3:i+6]
    v = target[k, :3, 3]
    u = v / radius(v)
    if kind == "length":
        return float(1000*np.sqrt(u @ block @ u))
    p = (np.eye(3) - np.outer(u, u)) * (radius(active[k, :3, 3])/radius(v))
    return float(1000*np.sqrt(np.linalg.eigvalsh(p @ block @ p.T)[-1]))


def stable_components(samples, active, factory):
    """Fit all 18 unknowns at the same active reference, then test each group."""
    dx, h, local = combine(samples)
    target = change(active, dx)
    n = len(samples)
    half = [change(active, combine(s)[0]) for s in (samples[:n//2], samples[n//2:])]
    result = dict(transforms=target.tolist(), components={})
    # The LM prior may not manufacture observability.
    if np.linalg.eigvalsh(h)[0] <= 1.e-6:
        return dict(result, reason="rank_deficient")
    cov = np.linalg.inv(h)
    for key in KEYS:
        camera, kind = key.split(".")
        k = int(camera)
        trial = single(active, target, key)
        step = distance(active[k], trial[k], kind)
        drift = distance(factory[k], trial[k], kind)
        split = distance(half[0][k], half[1][k], kind)
        sigma = uncertainty(cov, k, kind, active, target)
        max_sigma, max_split, max_step, max_drift = LIMITS[kind]
        i = 6*k
        # Test the sign of each local change along the proposed update.
        if kind == "rotation":
            projections = local[:, i:i+3] @ dx[i:i+3]
        elif kind == "direction":
            t = active[k, :3, 3]
            u = t/radius(t)
            projections = local[:, i+3:i+6] @ ((np.eye(3)-np.outer(u, u)) @ dx[i+3:i+6])
        else:
            t = active[k, :3, 3]
            lengths = np.linalg.norm(t+local[:, i+3:i+6], axis=1)
            projections = (lengths-radius(t))*(radius(target[k, :3, 3])-radius(t))
        support = int(np.sum(projections > 0))
        reasons = []
        if sigma > max_sigma or step <= 2*sigma:
            reasons.append("weak_information")
        if split > max_split or split >= step or support*3 < 2*n:
            reasons.append("unstable")
        if step > max_step or drift > max_drift:
            reasons.append("large_change")
        if kind == "length" and not length_in_range(k, radius(trial[k, :3, 3])):
            reasons.append("invalid_length")
        result["components"][key] = dict(step=step, drift=drift, split=split, sigma=sigma,
                                          support=support, reasons=reasons)
    return result


def assess(baseline, candidate, gain_pct):
    """Only fixed-extrinsic, identical-observation VI trials are comparable."""
    old, new = np.asarray(baseline), np.asarray(candidate)
    if (old.shape != (5,) or new.shape != (5,) or not np.isfinite([old, new]).all()
            or np.min([old, new]) < 0 or old.sum() <= 0):
        raise ValueError("Invalid profiled costs")
    gain = float(100.*(1.-new.sum()/old.sum()))
    reason = None
    if gain < gain_pct:
        reason = "insufficient_gain"
    elif np.any(new[:4] > 1.05*old[:4]):
        reason = "sensor_regression"
    return dict(gain_pct=gain, reason=reason)
