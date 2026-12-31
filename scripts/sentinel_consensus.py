"""Causal rotation consensus across independent Calib Sentinel stereo runs.

One sample per completed acquisition. Two subsequent acquisitions must
support the *same frozen mean* before an explicit opt-in at a session boundary.
No frame from the receiving session participates. Does not edit sensor files.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial.transform import Rotation


WARMUP = 12
HISTORY = 24
MIN_INLIERS = 5
MAX_SCATTER_DEG = .18
MAX_NOMINAL_SE_DEG = .07
MAX_DRIFT_DEG = .15
MAX_CHANGE_DEG = 1.
VALIDATIONS = 2


def rotation(q_wxyz):
    q = np.asarray(q_wxyz, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1.) > 1.e-5:
        raise ValueError("Expected a finite unit quaternion in wxyz order")
    return Rotation.from_quat(np.roll(q, -1))


def mean_rotation(rotations):
    """Intrinsic mean of a small cluster by successive tangent-space updates."""
    centre = rotations[0]
    for _ in range(12):
        step = (centre.inv() * rotations).as_rotvec().mean(axis=0)
        if np.linalg.norm(step) < 1.e-12:
            return centre
        centre = centre * Rotation.from_rotvec(step)
    raise ValueError("Rotation mean did not converge")


def estimate(records, reference):
    """Use whole recording votes. Pixel counts and support ratios are not precisions."""
    samples = [r for r in records if r.get("rotation_wxyz") is not None]
    n = len(samples)
    if not n:
        return dict(stable=False, samples=0, inliers=0, reasons=["no_rotation_support"])
    base = rotation(reference["rotation_wxyz"])
    values = Rotation.concatenate([rotation(r["rotation_wxyz"]) for r in samples])
    # Median geodesic distance to a medoid is invariant to quaternion sign.
    dist = np.array([np.rad2deg((r.inv() * values).magnitude()) for r in values])
    radius = dist[np.argmin(dist.sum(axis=1))]
    med = np.median(radius)
    mad = np.median(abs(radius - med))
    gate = float(np.clip(med + 3 * 1.4826 * mad, .05, .30))
    good = radius <= gate
    inside = values[good]
    centre = mean_rotation(inside)
    errors = np.rad2deg((centre.inv() * inside).as_rotvec())
    k = len(inside)
    change = np.rad2deg((base.inv() * centre).as_rotvec())
    q = np.roll(centre.as_quat(), 1)
    if np.dot(q, reference["rotation_wxyz"]) < 0:
        q = -q
    rejected = [s["worldcode"] for s, ok in zip(samples, good) if not ok]
    reasons = []
    result = dict(samples=n, inliers=k, rejected=rejected, gate_deg=gate,
                  rotation_wxyz=q.tolist(), delta_local_deg=change.tolist(),
                  change_deg=float(np.linalg.norm(change)))
    if k < MIN_INLIERS or k < .6 * n:
        reasons.append("insufficient_consensus")
    if result["change_deg"] > MAX_CHANGE_DEG:
        reasons.append("large_correction")
    if k > 1:
        cov = np.cov(errors, rowvar=False)
        scatter = np.sqrt(max(0., np.linalg.eigvalsh(cov)[-1]))
        # Descriptive only. Between-record bias and common scene effects
        # are not covered by the independent-sample standard error.
        se = scatter / np.sqrt(k)
        early, late = mean_rotation(inside[:k // 2]), mean_rotation(inside[k // 2:])
        drift = float(np.rad2deg((early.inv() * late).magnitude()))
        result.update(cov_deg2=cov.tolist(), scatter_deg=float(scatter),
                      nominal_se_deg=float(se), half_difference_deg=drift)
        if scatter > MAX_SCATTER_DEG or se > MAX_NOMINAL_SE_DEG:
            reasons.append("dispersed")
        if drift > MAX_DRIFT_DEG:
            reasons.append("inconsistent_halves")
    return dict(**result, stable=not reasons, reasons=reasons)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def atomic_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, allow_nan=False, indent=2) + "\n"
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(content)
    os.replace(f.name, path)


def same_edge(a, b):
    ra, rb = [rotation(p["rotation_wxyz"]) for p in (a, b)]
    ta, tb = [np.asarray(p["translation_m"], dtype=float) for p in (a, b)]
    return (ta.shape == tb.shape == (3,) and np.isfinite(ta).all() and
            np.linalg.norm(ta) > 1.e-6 and np.linalg.norm(ta - tb) < 1.e-8 and
            (ra.inv() * rb).magnitude() < 1.e-7)


def parse_run(path, validate=False):
    """Read the per-pair result, not the outer job summary or a diagnostic vote."""
    result = read(path)
    device = read(path.parent / "device.json")
    statuses = {"CANDIDATE", "ONLINE_NOT_BETTER", "UNKNOWN"}
    if validate:
        statuses.add("PREPARED")
    if (result.get("schema_version") != 2 or result.get("camera_method") not in ("direct", "shared")
            or result.get("status") not in statuses
            or result["selection"].get("frame") != "right_to_left"
            or any(device[key] != result[key] for key in ("worldcode", "group", "cameras"))
            or len(device["cameras"]) != 2
            or not device["worldcode"].startswith("worldcode_" + device["device"] + "_")):
        raise ValueError(f"Unexpected Sentinel stereo result {path}")
    ref = result["reference"]["right_to_left"]
    if not same_edge(ref, ref) or not result["calibration_version"]:
        raise ValueError("Invalid factory edge")
    identity = dict(device=device["device"], cameras=device["cameras"],
                    version=result["calibration_version"], group=result["group"])
    windows = result["input_qc"]["windows"]
    required = {"fit", "holdout-01", "holdout-02", "holdout-03"}
    if not required.issubset(windows):
        raise ValueError("Require one fit and three independent validation windows")
    spans = sorted(w["source_window_ns"] for w in windows.values())
    if (any(len(x) != 2 or not all(type(t) is int for t in x) or x[0] >= x[1] for x in spans)
            or any(x[1] > y[0] for x, y in zip(spans, spans[1:]))):
        raise ValueError("Invalid or overlapping Sentinel windows")
    sample = dict(worldcode=device["worldcode"], start_ns=spans[0][0], end_ns=spans[-1][1],
                  action=result["selection"]["action"])
    sel = result["selection"]
    confidence = result["confidence"]["rotation"]
    if (not validate and result["status"] == "CANDIDATE" and sel["update_rotation"] is True
            and confidence["eligible"] is True and confidence["counts"]["ONLINE"] >= 2):
        q = sel["updates"]["Rotation"]
        if (rotation(q).inv() * rotation(sel["pose"]["right_to_left"]["rotation_wxyz"])).magnitude() > 1.e-8:
            raise ValueError("Inconsistent Sentinel rotation fields")
        sample.update(rotation_wxyz=q, wins=confidence["counts"]["ONLINE"])
    return identity, ref, sample, result


def check_mean(folder, result, frozen):
    """Re-evaluate on the actual later images using the native Sentinel voter."""
    from calib_sentinel.camera_calibration import holdout, selection
    from calib_sentinel.imu_calibration.preparation.inputs import Extrinsic

    prepared = read(folder / "prepared.json")
    qc = prepared["input_qc"]
    if (prepared["worldcode"] != result["worldcode"]
            or prepared["calibration_version"] != result["calibration_version"]
            or qc["windows"] != result["input_qc"]["windows"]
            or not same_edge(prepared["secondary_calibration"]["to_primary"],
                             result["reference"]["right_to_left"])):
        raise ValueError("Mismatched validation data")
    # Allow relocating a complete calibration folder without touching the source.
    qc["mask"]["raw"] = str(folder / "raw-mask.png")
    windows = {}
    for i in range(1, 4):
        key = f"holdout-{i:02d}"
        windows[key] = dict(qc["windows"][key], bag=str(folder / f"{key}.bag"))
    offline = Extrinsic.from_dict(result["reference"]["right_to_left"])
    proposed = Extrinsic(np.asarray(frozen["rotation_wxyz"]), offline.t_m)
    poses = {"offline": offline, "rotation": proposed}
    trials, pooled, _ = holdout.compare_windows(
        windows, qc, np.asarray(prepared["K"]), np.asarray(prepared["D"]),
        np.asarray(prepared["secondary_calibration"]["D"]), poses)
    choice, scores, _ = selection.choose(trials, pooled)
    return dict(passed=choice == "rotation", votes=scores["rotation"]["counts"],
                pooled_deg=pooled, reasons=scores["rotation"]["reason_codes"])


def advance(state, path, validate=False):
    identity, ref, sample, result = parse_run(path, validate)
    if state is None:
        state = dict(schema="tiger-sentinel-v1", identity=identity, reference=ref,
                     samples=[], validation=[], through_ns=0)
    if (state["schema"] != "tiger-sentinel-v1" or identity != state["identity"]
            or not same_edge(ref, state["reference"])):
        raise ValueError("Device, pair, calibration version or factory pose changed")
    if (sample["start_ns"] < state["through_ns"]
            or any(r["worldcode"] == sample["worldcode"]
                   for r in state["samples"] + state["validation"])):
        raise ValueError("Duplicate, overlapping or out-of-order recording")
    if validate:
        if "estimate" not in state:
            raise ValueError("No observations to validate")
        frozen = state["estimate"]
        if not frozen["stable"]:
            raise ValueError("Collect more consistent samples before validation")
        evidence = check_mean(path.parent, result, frozen)
        checks = (state["validation"] + [dict(worldcode=sample["worldcode"],
                                             start_ns=sample["start_ns"], end_ns=sample["end_ns"],
                                             tested_wxyz=frozen["rotation_wxyz"], **evidence)])[-VALIDATIONS:]
        state = dict(state, validation=checks)
    else:
        records = (state["samples"] + [sample])[-HISTORY:]
        state = dict(state, samples=records, estimate=estimate(records, ref), validation=[])
    ok = (len(state["validation"]) == VALIDATIONS and
          all(x["passed"] for x in state["validation"]))
    return dict(state, through_ns=sample["end_ns"], geometry_validated=ok)


def for_session(state, calibration, cameras, worldcode, start_ns):
    """Return a checked replacement of just the secondary rotation, or None."""
    key = state["identity"]
    a, b = cameras
    secondary = next((c["calibration"] for c in calibration["sensors"]["camera"] if c["name"] == b), None)
    if (state["schema"] != "tiger-sentinel-v1" or list(cameras) != key["cameras"]
            or key["device"] != calibration["alias"]
            or not worldcode.startswith("worldcode_" + key["device"] + "_")
            or str(calibration["calibrate_date"]) != key["version"]
            or not secondary or secondary.get("ParentName") != a):
        raise ValueError("Sentinel state does not describe this camera pair and device")
    factory = dict(rotation_wxyz=secondary["Ext"]["Rotation"],
                   translation_m=secondary["Ext"]["Translation"])
    if not same_edge(state["reference"], factory):
        raise ValueError("Sentinel prior does not match the factory extrinsics")
    records = state["samples"] + state["validation"]
    if (not records or state["through_ns"] != records[-1]["end_ns"]
            or start_ns < state["through_ns"] or any(worldcode == r["worldcode"] for r in records)
            or len(set(r["worldcode"] for r in records)) != len(records)
            or any(r["start_ns"] >= r["end_ns"] for r in records)
            or any(x["end_ns"] > y["start_ns"] for x, y in zip(records, records[1:]))):
        raise ValueError("Sentinel results must precede this new acquisition, without overlap")
    if not state["geometry_validated"]:
        return None
    calc = estimate(state["samples"], factory)
    checks = state["validation"]
    if (not calc["stable"] or len(checks) != VALIDATIONS
            or any(not r["passed"] or r["votes"]["ONLINE"] < 2 or
                   not np.allclose(calc["rotation_wxyz"], r["tested_wxyz"], rtol=0., atol=1.e-10)
                   for r in checks)):
        raise ValueError("Inconsistent Sentinel validation evidence")
    return calc["rotation_wxyz"]


def validation_due(state):
    """Collect twelve recording decisions, then freeze the pose for two checks."""
    return bool(state and len(state["samples"]) >= WARMUP and state["estimate"]["stable"]
                and (len(state["validation"]) < VALIDATIONS or state["geometry_validated"]))


def stream(state_path, sources, root, group, calib, work):
    """Update once after each closed WorldCode; a crash never publishes a partial state."""
    import subprocess
    import tempfile

    for source in sources:
        state = read(state_path) if state_path.exists() else None
        validate = validation_due(state)
        if source.is_dir():
            if root is None or group is None or calib is None or work is None:
                raise ValueError("Raw input requires --sentinel-root, --group, --calib-yaml and --work")
            work.mkdir(parents=True, exist_ok=True)
            run = Path(tempfile.mkdtemp(dir=work, prefix=group + "-")) / "run"
            cmd = [sys.executable, "-m", "calib_sentinel.camera_calibration",
                   "--input-dir", str(source.resolve()), "--worldcode", source.name,
                   "--calib-yaml", str(calib.resolve()), "--output-dir", str(run.resolve()),
                   "--group", group, "--camera-method", "direct", "--video-suffix", "_960",
                   "--shutter", "rs-mid", "--timestamp-event", "center", "--threads", "3"]
            if validate:
                cmd.append("--prepare-only")
            subprocess.run(cmd, cwd=root, check=True)
            source = run / "result.json"
        state = advance(state, source.resolve(), validate)
        atomic_save(state_path, state)
        progress(state, validate, source)


def progress(state, validate, path):
    e = state["estimate"]
    print(path.parent, "check" if validate else "collect", e["inliers"],
          e.get("delta_local_deg"), e["reasons"],
          state["validation"][-1] if validate else "",
          "Geometry validated" if state["geometry_validated"] else "Keep factory calibration", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True, help="one JSON per physical camera pair")
    parser.add_argument("--collect", type=Path, nargs="+", help="chronological per-group result.json files")
    parser.add_argument("--validate", type=Path, nargs="+", help="later per-group results with raw Sentinel bags")
    parser.add_argument("--sentinel-root", type=Path, help="checkout containing calib_sentinel/")
    parser.add_argument("--step", type=Path, nargs="+",
                        help="automatically process closed WorldCodes or per-pair results in timestamp order")
    parser.add_argument("--group", choices=("left", "right", "fpv"))
    parser.add_argument("--work", type=Path, help="directory for raw-input Sentinel artifacts")
    parser.add_argument("--calib-yaml", type=Path)
    args = parser.parse_args()
    if bool(args.step) == bool(args.collect or args.validate):
        parser.error("choose automatic --step or explicit --collect / --validate")
    if args.sentinel_root:
        sys.path.insert(0, str(args.sentinel_root.resolve()))
    if args.step:
        stream(args.state, args.step, args.sentinel_root, args.group, args.calib_yaml, args.work)
        return
    state = read(args.state) if args.state.exists() else None
    for validate, paths in [(False, args.collect), (True, args.validate)]:
        for path in paths or []:
            state = advance(state, path.resolve(), validate)
            progress(state, validate, path)
    atomic_save(args.state, state)


if __name__ == "__main__":
    main()
