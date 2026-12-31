"""Incremental calibration of the three 6-DoF edges of an iSuit wrist.

With --online, use continuous motion-gated fitting and independent validation.
Otherwise use completed WorldCodes in time order. The first twelve provide information,
then two unseen recordings check the same frozen estimate. Acceptance never
modifies a device, the active estimator or the input calibration.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

from rig_observations import RigChart, PRIOR, change, reference, cameras_for, windows
from sentinel_consensus import read, atomic_save

SCHEMA = "tiger-full-rig-v1"
WARMUP = 12
MIN_SEGMENTS = 6
MEMORY = 24


def window_reason(row):
    if "failure" in row:
        return row["failure"]
    if row["motion_m"] < .03:
        return "small_motion"
    if np.linalg.norm(row["accel_bias"]) > .6 or np.linalg.norm(row["gyro_bias"]) > .05:
        return "large_bias"
    return information_reason(row)


def information_reason(row):
    h, rhs = np.asarray(row["info"]), np.asarray(row["rhs"])
    if (rhs.ndim != 1 or not rhs.size or h.shape != (rhs.size, rhs.size) or
            not np.isfinite(h).all() or not np.isfinite(rhs).all() or
            not np.allclose(h, h.T, atol=1.e-7) or
            np.linalg.eigvalsh(h)[0] < -1.e-5):
        return "invalid_information"
    return None


def summarize(rows):
    """Each acquisition contributes the average information of its usable windows."""
    verdicts = list(map(window_reason, rows))
    usable = [r for r, why in zip(rows, verdicts) if not why]
    reasons = Counter(why for why in verdicts if why)
    result = dict(windows=len(rows), usable=len(usable), rejected=dict(reasons))
    if len(usable) >= 2:
        result.update(info=np.mean([r["info"] for r in usable], axis=0).tolist(),
                      rhs=np.mean([r["rhs"] for r in usable], axis=0).tolist())
    return result


def combine(samples, chart=None):
    """Huber weighting between recordings, with a single weak factory prior."""
    h = np.asarray([s["info"] for s in samples])
    b = np.asarray([s["rhs"] for s in samples])
    prior = np.diag((chart.prior if chart else PRIOR)**-2)
    if h.shape[1:] != prior.shape or b.shape != h.shape[:2]:
        raise ValueError("Inconsistent rig information dimension for calibration policy")
    local = np.linalg.solve(h+prior, b[:, :, None])[:, :, 0]
    weights = np.ones(len(samples))
    for _ in range(5):
        info = np.einsum("i,ijk->jk", weights, h)
        x = np.linalg.solve(info+prior, weights @ b)
        dist = np.sqrt(np.maximum(0., np.einsum("ni,nij,nj->n", local-x, h, local-x)))
        weights = np.minimum(1., max(1., 2.*np.median(dist))/np.maximum(dist, 1.e-8))
    return x, info, local


def presentation(rig, delta):
    moved = change(rig, delta)
    v = delta.reshape(3, 6)
    return dict(transforms=moved.tolist(), rotation_deg=np.rad2deg(v[:, :3]).tolist(),
                translation_mm=(1000*v[:, 3:]).tolist(),
                lengths_mm=(1000*np.linalg.norm(moved[:, :3, 3], axis=1)).tolist())


def estimate(records, identity, lock_main_baseline=False, lock_primary=False):
    good = [r for r in records if "info" in r]
    ref = np.asarray(identity["reference"])
    n = len(good)
    if not n:
        return dict(stable=False, samples=0, reasons=["no_valid_records"])
    from calib_sentinel import baseline_prior

    chart = RigChart(ref, lock_main_baseline, lock_primary) if lock_main_baseline or lock_primary else None
    delta, h, local = combine(good, chart)
    result = presentation(ref, chart.lift(delta) if chart else delta)
    reasons = []
    if n < MIN_SEGMENTS or n < len(records)*.6:
        reasons.append("too_few_records")
    if n > 1:
        early, late = [combine(rows, chart)[0] for rows in (good[:n//2], good[n//2:])]
        if chart:
            early, late = chart.lift(early), chart.lift(late)
            local = np.array([chart.lift(x) for x in local])
        drift = (early-late).reshape(3, 6)
        result.update(split_deg=np.rad2deg(np.linalg.norm(drift[:, :3], axis=1)).tolist(),
                      split_mm=(1000*np.linalg.norm(drift[:, 3:], axis=1)).tolist())
        if max(result["split_deg"]) > .3 or max(result["split_mm"]) > 5:
            reasons.append("split_inconsistent")
        result["record_std"] = np.std(local, axis=0, ddof=1).reshape(3, 6).tolist()
    # No prior in this test. Use data observability and between-record checks.
    if np.linalg.eigvalsh(h)[0] <= 1.e-6:
        reasons.append("rank_deficient")
    else:
        cov = np.linalg.inv(h)
        if chart:
            p = chart.jacobian(delta)
            cov = p @ cov @ p.T
        peaks = [np.sqrt(np.linalg.eigvalsh(cov[k:k+3, k:k+3])[-1]) for k in range(0, 18, 3)]
        result.update(sigma_deg=np.rad2deg(peaks[::2]).tolist(), sigma_mm=(1000*np.array(peaks[1::2])).tolist())
        if max(result["sigma_deg"]) > .2 or max(result["sigma_mm"]) > 3:
            reasons.append("weak_information")
    if (max(np.linalg.norm(result["rotation_deg"], axis=1)) > 2 or
            np.any(np.linalg.norm(result["translation_mm"], axis=1) > [30, 10, 12])):
        reasons.append("large_change")
    for k in (1, 2):
        prior = baseline_prior.evaluate_baseline(identity["pair"].split("-")[0],
                                                 result["lengths_mm"][k]/1000, None,
                                                 camera=identity["cameras"][k])
        result[f"prior_cam{k}"] = prior.status
        if prior.status == baseline_prior.FAIL:
            reasons.append(f"cam{k}_length_out_of_range")
    return dict(**result, samples=n, stable=not reasons, reasons=reasons)


def calibration_policy(lock_main_baseline=False, min_baseline_gain_pct=0.,
                       lock_primary=False, min_edge_gain_pct=0.):
    """An absent policy preserves the original free-length v1 snapshots."""
    if (not 0. <= min_baseline_gain_pct < 100. or not 0. <= min_edge_gain_pct < 100.
            or (lock_main_baseline and min_baseline_gain_pct)):
        raise ValueError("Invalid calibration policy")
    options = dict(lock_main_baseline=lock_main_baseline, min_baseline_gain_pct=min_baseline_gain_pct,
                   lock_primary=lock_primary, min_edge_gain_pct=min_edge_gain_pct)
    return {k: v for k, v in options.items() if v}


def constraints(record):
    return dict(lock_main_baseline=record.get("lock_main_baseline", False),
                lock_primary=record.get("lock_primary", False))


def gains(record):
    return dict(min_baseline_gain_pct=record.get("min_baseline_gain_pct", 0.),
                min_edge_gain_pct=record.get("min_edge_gain_pct", 0.))


def policy_of(record):
    return calibration_policy(**constraints(record), **gains(record))


def metadata(worldcode, identity, offset_ms, row_us, **policy):
    return dict(worldcode=worldcode, identity=identity, offset_ms=offset_ms, row_us=row_us,
                **calibration_policy(**policy))


def check_next(state, meta, start_ns):
    if not meta["worldcode"].startswith("worldcode_" + meta["identity"]["device"] + "_"):
        raise ValueError("Recording and calibration do not match")
    if state is not None:
        old, new = state["identity"].copy(), meta["identity"].copy()
        ref, current = old.pop("reference"), new.pop("reference")
        if policy_of(state) != policy_of(meta):
            raise ValueError("Calibration policy changed. Use a separate calibration state")
        if (state["schema"] != SCHEMA or old != new or
                not np.allclose(ref, current, rtol=0., atol=1.e-12) or
                any(state[k] != meta[k] for k in ("offset_ms", "row_us"))):
            raise ValueError("Device, calibration, timing or group changed")
        if (start_ns <= state["through_ns"] or
                any(meta["worldcode"] == r["worldcode"] for r in state["records"]+state["checks"])):
            raise ValueError("Duplicate, overlapping or out-of-order recording")


def update(state, meta, rows, check=False):
    if not rows or any(r["start_ns"] >= r["end_ns"] for r in rows) or any(
            x["end_ns"] >= y["start_ns"] for x, y in zip(rows, rows[1:])):
        raise ValueError("Require disjoint ordered windows")
    check_next(state, meta, rows[0]["start_ns"])
    span = dict(worldcode=meta["worldcode"], start_ns=rows[0]["start_ns"], end_ns=rows[-1]["end_ns"])
    if state is None:
        state = dict(schema=SCHEMA, identity=meta["identity"], offset_ms=meta["offset_ms"],
                     row_us=meta["row_us"], records=[], checks=[], **policy_of(meta))
    locks = constraints(state)
    if check:
        if len(state["records"]) < WARMUP or not state["estimate"].get("transforms"):
            raise ValueError("Collect more recordings before validation")
        ref = np.array(state["identity"]["reference"])
        names = controls(ref, np.array(state["estimate"]["transforms"]), **locks).keys()
        if any(r["trials"].keys() != names for r in rows if "trials" in r):
            raise ValueError("Incomplete controls for calibration policy")
        evidence = compare(rows, **gains(state))
        checks = (state["checks"]+[dict(**span, **evidence, tested=np.array(state["estimate"]["transforms"]).tolist())])[-2:]
        state = dict(state, checks=checks)
    else:
        record = dict(**span, **summarize(rows))
        history = (state["records"]+[record])[-MEMORY:]
        state = dict(state, records=history, estimate=estimate(history, state["identity"], **locks), checks=[])
    passed = (state["estimate"]["stable"] and len(state["checks"]) == 2
              and all(r["passed"] for r in state["checks"]))
    return dict(state, through_ns=span["end_ns"], validated=passed)


def controls(ref, moved, lock_main_baseline=False, lock_primary=False):
    # Each control fixes a single component of the frozen rig at factory.
    result = {"reference": ref, "full": moved}
    if lock_primary and not np.allclose(ref[0], moved[0], rtol=0., atol=1.e-12):
        raise ValueError("Frozen rig changed the primary camera to IMU transform")
    for k in range(1 if lock_primary else 0, 3):
        rig = moved.copy()
        rig[k] = ref[k]
        result[f"original_edge{k}"] = rig
    if lock_main_baseline and abs(np.linalg.norm(ref[1, :3, 3]) - np.linalg.norm(moved[1, :3, 3])) > 1.e-12:
        raise ValueError("Frozen rig changed the locked baseline")
    # Restoring the length of a constrained candidate would compare it to itself.
    for k in range(2 if lock_main_baseline else 1, 3):
        rig = moved.copy()
        rig[k, :3, 3] *= np.linalg.norm(ref[k, :3, 3]) / np.linalg.norm(moved[k, :3, 3])
        result[f"original_length{k}"] = rig
    return result


def solve_window(data, meta, frozen=None):
    from rig_window import initialize, optimize, DegenerateGeometry
    row = dict(start_ns=int(data["start_ns"]), end_ns=int(data["end_ns"]))
    try:
        if "failure" in data:
            raise DegenerateGeometry(str(data["failure"]))
        ref = np.array(meta["identity"]["reference"])
        init = initialize(data, ref, meta["identity"]["noise"])
        locks = constraints(meta)
        if frozen is None:
            row.update(optimize(init, ref, **locks))
        else:
            trials = {}
            for name, rig in controls(ref, np.array(frozen), **locks).items():
                fit = optimize(init, rig, fixed=True)
                trials[name] = fit["loss"]
            row.update(trials=trials, observations=fit["observations"])
    except (DegenerateGeometry, np.linalg.LinAlgError) as exc:
        row["failure"] = str(exc)
    return row


def required_ratio(name, min_baseline_gain_pct, min_edge_gain_pct):
    if name == "original_length1":
        return 1. - min_baseline_gain_pct / 100.
    if name.startswith("original_edge"):
        return 1. - min_edge_gain_pct / 100.
    return 1.


def validation_reasons(votes, usable, pooled, min_baseline_gain_pct, min_edge_gain_pct):
    """Recheck saved evidence using the same criteria as a live validation."""
    reasons = []
    for name, count in votes.items():
        ratio = required_ratio(name, min_baseline_gain_pct, min_edge_gain_pct)
        if (not 2 <= count <= usable or 3*count < 2*usable or
                not np.sum(pooled["full"]) < ratio*np.sum(pooled[name])):
            reasons.append(name)
    if np.any(np.asarray(pooled["full"])[:4] > 1.05*np.asarray(pooled["reference"])[:4]):
        reasons.append("sensor_regression")
    return reasons


def compare(rows, min_baseline_gain_pct=0., min_edge_gain_pct=0.):
    """Compare profiled VI objectives on identical pixels and motion intervals."""
    trials = [row["trials"] for row in rows if "trials" in row]
    result = dict(windows=len(rows), usable=len(trials),
                  rejected=dict(Counter(r["failure"] for r in rows if "failure" in r)))
    if not trials:
        return dict(**result, passed=False, reasons=["no_matched_trials"])
    scores = {k: np.asarray([item[k] for item in trials]) for k in trials[0]}
    pooled = {k: np.sum(v, axis=0) for k, v in scores.items()}
    losses = {k: np.sum(v, axis=1) for k, v in scores.items()}
    votes = {}
    if min_baseline_gain_pct and "original_length1" not in scores:
        raise ValueError("Missing main baseline control")
    for name, old in losses.items():
        if name == "full":
            continue
        ratio = .95 if name == "reference" else required_ratio(name, min_baseline_gain_pct, min_edge_gain_pct)
        votes[name] = int(np.sum(losses["full"] < ratio*old))
    reasons = validation_reasons(votes, len(trials), pooled, min_baseline_gain_pct, min_edge_gain_pct)
    if min_baseline_gain_pct or min_edge_gain_pct:
        result["thresholds"] = dict(min_baseline_gain_pct=min_baseline_gain_pct, min_edge_gain_pct=min_edge_gain_pct)
    return dict(**result, passed=not reasons, votes=votes, reasons=reasons,
                pooled={k: v.tolist() for k, v in pooled.items()})


def validation_due(state):
    return bool(state and len(state["records"]) >= WARMUP and state["estimate"]["stable"] and
                (len(state["checks"]) < 2 or state["validated"]))


def process(state, meta, sequence):
    """The same API accepts a live source of closed, non-overlapping track windows."""
    validate = validation_due(state)
    frozen = state["estimate"]["transforms"] if validate else None
    rows = []
    for data in sequence:
        if not rows:
            check_next(state, meta, int(data["start_ns"]))
        rows.append(solve_window(data, meta, frozen))
    return update(state, meta, rows, validate)


def for_session(state, calibration, pair, code, start_ns, row_us):
    """A new, validated rig only affects Tiger's working geometry."""
    if state["schema"] in ("tiger-online-rig-v1", "tiger-online-rig-v2"):
        from online_rig import for_session as online_session
        return online_session(state, calibration, pair, code, start_ns, row_us)
    from prepare_worldcode import matrix_to_quaternion_wxyz
    from copy import deepcopy

    identity = reference(calibration, pair)
    check_next(state, metadata(code, identity, state["offset_ms"], row_us, **policy_of(state)), start_ns)
    records = state["records"] + state["checks"]
    if (not records or state["through_ns"] != records[-1]["end_ns"]
            or any(r["start_ns"] >= r["end_ns"] for r in records)
            or any(a["end_ns"] >= b["start_ns"] for a, b in zip(records, records[1:]))
            or len({r["worldcode"] for r in records}) != len(records)):
        raise ValueError("Invalid full-rig time history")
    if not state["validated"]:
        return None
    if len(state["records"]) < WARMUP or len(state["checks"]) != 2:
        raise ValueError("Insufficient independent evidence")
    est = state["estimate"]
    rig = np.asarray(est["transforms"])
    if (not est["stable"] or est["reasons"] or est["samples"] < MIN_SEGMENTS or rig.shape != (3, 4, 4)
            or not np.isfinite(rig).all() or not np.allclose(rig[:, 3], [0, 0, 0, 1])
            or not np.allclose(rig[:, :3, :3].transpose(0, 2, 1) @ rig[:, :3, :3], np.eye(3))
            or np.min(np.linalg.det(rig[:, :3, :3])) < .99999
            or any(not c["passed"] or c["tested"] != est["transforms"] or
                   c["usable"] < 2 or c["reasons"] for c in state["checks"])):
        raise ValueError("Full rig does not match validation evidence")
    # Reconstruct the mean from the per-record information in the saved state.
    # Applying a snapshot only needs NumPy/SciPy, not the external solver.
    retained = [r for r in state["records"] if "info" in r]
    if len(retained) != est["samples"]:
        raise ValueError("Inconsistent number of calibrated recordings")
    ref = np.array(identity["reference"])
    locks = constraints(state)
    chart = RigChart(ref, **locks) if any(locks.values()) else None
    delta, _, _ = combine(retained, chart)
    target = change(ref, chart.lift(delta) if chart else delta)
    expected = controls(ref, rig, **locks).keys() - {"full"}
    for c in state["checks"]:
        if c["votes"].keys() != expected or c["pooled"].keys() != expected | {"full"}:
            raise ValueError("Inconsistent validation controls")
        if gains(c.get("thresholds", {})) != gains(state):
            raise ValueError("Validation thresholds differ from the saved policy")
        if validation_reasons(c["votes"], c["usable"], c["pooled"], **gains(state)):
            raise ValueError("Saved evidence does not meet calibration requirements")
    if not np.allclose(target, rig, rtol=0., atol=1.e-10):
        raise ValueError("Full rig no longer matches the fitted observations")
    camera_names = identity["cameras"]
    values = {camera_names[1]: rig[1], camera_names[2]: rig[2]}
    if not locks["lock_primary"]:
        values[identity["imu"]] = np.linalg.inv(rig[0])
    out = deepcopy(calibration)
    for kind in ("camera", "imu"):
        for sensor in out["sensors"][kind]:
            if sensor["name"] in values:
                tr = values[sensor["name"]]
                sensor["calibration"]["Ext"].update(
                    Rotation=matrix_to_quaternion_wxyz(tr[:3, :3]).tolist(),
                    Translation=tr[:3, 3].tolist())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True, help="Single-writer calibration checkpoint")
    parser.add_argument("--sentinel-root", type=Path, required=True)
    parser.add_argument("--calib-yaml", type=Path, required=True)
    parser.add_argument("--pair", choices=("left-hand", "right-hand"), required=True)
    parser.add_argument("--offset-ms", type=float, required=True)
    parser.add_argument("--online", action="store_true",
                        help="Continuously gate, fit, validate and promote one or more camera components")
    import rig_options
    rig_options.add_options(parser)
    parser.add_argument("--lock-primary", action="store_true",
                        help="Keep the full primary camera to IMU transform at factory")
    parser.add_argument("--min-edge-gain-pct", type=float, default=0.,
                        help="Require an independent held-out cost improvement for each changed edge")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--lock-main-baseline", action="store_true",
                       help="Constrain the main stereo length during every solve and merge")
    group.add_argument("--min-baseline-gain-pct", type=float, default=0.,
                       help="Require this percent VI cost reduction over restoring only the main length")
    parser.add_argument("--rs-row-delay-fullres-us", type=float, default=19.02)
    parser.add_argument("--step", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if not args.online and rig_options.requested(args):
        parser.error("Component selection and continuous validation require --online")
    if not (abs(args.offset_ms) < 100 and 0 < args.rs_row_delay_fullres_us < 100):
        parser.error("Expected finite camera/IMU timing and positive readout")
    try:
        policy = calibration_policy(args.lock_main_baseline, args.min_baseline_gain_pct,
                                 args.lock_primary, args.min_edge_gain_pct)
    except ValueError:
        parser.error("Gains must be between 0 (inclusive) and 100 (exclusive)")
    sys.path.insert(0, str(args.sentinel_root.resolve()))
    cv2.setNumThreads(1)
    calib = yaml.safe_load(args.calib_yaml.read_text())
    identity = reference(calib, args.pair)
    if args.online:
        if policy:
            parser.error("--online always estimates all 18 variables. Select writes with --update-components")
        import online_rig
        try:
            config = rig_options.resolve(args, args.state)
        except ValueError as exc:
            parser.error(str(exc))
        engine = online_rig.open_stream(identity, args.offset_ms, args.rs_row_delay_fullres_us,
                                        args.sentinel_root, args.state, config)
        for path in args.step:
            online_rig.run_recording(engine, path)
        return
    cams = cameras_for(identity, args.sentinel_root)
    state = read(args.state) if args.state.exists() else None
    for path in args.step:
        meta = metadata(path.name, identity, args.offset_ms, args.rs_row_delay_fullres_us, **policy)
        source = windows(path, identity, cams, args.offset_ms, args.rs_row_delay_fullres_us)
        state = process(state, meta, source)
        atomic_save(args.state, state)
        print(path.name, "records", len(state["records"]), "used", state["estimate"]["samples"],
              "lengths_mm", state["estimate"].get("lengths_mm"), "checks", len(state["checks"]),
              "validated", state["validated"], flush=True)


if __name__ == "__main__":
    main()
