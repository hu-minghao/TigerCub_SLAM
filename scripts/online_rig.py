"""Continuous, causal three-camera calibration. One writer per wrist."""
from copy import deepcopy
from pathlib import Path
import json
import sys

import cv2
import numpy as np

import rig_consensus as rolling
import rig_holdout
import rig_stereo
import rig_observations as ro
from rig_statistics import check_policy, rolling_policy
from rig_calibration import information_reason
from rig_components import KEYS, policy, single, stable_components, assess
from rig_gates import motion_gate, track_gate, solution_gate
from sentinel_consensus import atomic_save, read

SCHEMA = "tiger-online-rig-v1"
SCHEMAS = (SCHEMA, rolling.SCHEMA)
MAX_AGE_NS = 120_000_000_000
MAX_GAP_NS = 5_000_000_000


def initial_state(identity, offset_ms, row_us, config):
    if not (abs(offset_ms) < 100 and 0 < row_us < 100):
        raise ValueError("Invalid calibration timing")
    if config.get("method") == "median":
        check_policy(config)
        return dict(schema=rolling.SCHEMA, identity=identity, offset_ms=offset_ms, row_us=row_us,
                    policy=config, through_ns=-1, active=identity["reference"], version=0,
                    updates=[], fit=[], pending=None, counts={}, seen=0)
    if config != policy(",".join(config["enabled"]) or "none", config["fit_windows"],
                         config["wins"], config["gain_pct"]):
        raise ValueError("Invalid component policy")
    return dict(schema=SCHEMA, identity=identity, offset_ms=offset_ms, row_us=row_us,
                policy=config, through_ns=-1, active=identity["reference"], version=0,
                updates=[], fit=[], frozen=None, checks=[], counts={}, seen=0)


def eligible(estimate, config):
    return [k for k in config["enabled"] or KEYS if k in estimate["components"]
            and not estimate["components"][k]["reasons"]]


def streaks(checks, key, config):
    gains = []
    previous = None
    for row in checks:
        if row.get("interrupted") or (previous is not None and row["start_ns"]-previous > MAX_GAP_NS):
            gains = []
        previous = row["end_ns"]
        if key not in row.get("trials", {}):
            gains = []
            continue
        score = assess(row["current"], row["trials"][key], config["gain_pct"])
        gains = [] if score["reason"] else gains + [score["gain_pct"]]
    return gains


def committed_key(checks, keys, config):
    passing = {k: v for k in keys if len(v := streaks(checks, k, config)) >= config["wins"]}
    # Never install an untested combination of independently useful changes.
    return max(passing, key=lambda k: min(passing[k]), default=None)


def check_order(rows, through):
    for row in rows:
        if not through < row["start_ns"] < row["end_ns"]:
            raise ValueError("Overlapping, repeated or unordered calibration window")
        through = row["end_ns"]
    return through


def verify(state, identity, offset_ms, row_us, config):
    """Reconstruct every published version from its supporting fit and trials."""
    expected = initial_state(identity, offset_ms, row_us, config)
    if any(expected[k] != state[k] for k in ("schema", "policy", "offset_ms", "row_us")):
        raise ValueError("Online rig schema, timing or policy changed")
    a, b = dict(identity), dict(state["identity"])
    factory, stored = np.asarray(a.pop("reference")), np.asarray(b.pop("reference"))
    if a != b or not np.allclose(factory, stored, atol=1.e-12, rtol=0.):
        raise ValueError("Online rig device, group or factory calibration changed")
    if (state["version"] != len(state["updates"]) or
            state["seen"] != sum(state["counts"].values()) or
            state["counts"].get("update", 0) != state["version"]):
        raise ValueError("Missing online rig history")
    if state["schema"] == rolling.SCHEMA:
        active = rolling.verify_history(state)
    else:
        active = _verify_batch(state, stored, config)
    if (np.shape(state["active"]) != (3, 4, 4) or
            not np.allclose(active, state["active"], atol=1.e-12, rtol=0.)
            or (state["seen"] and state["last"]["end_ns"] != state["through_ns"])):
        raise ValueError("Active rig does not match online history")


def _verify_batch(state, stored, config):
    active = stored
    through = -1
    for proof in [*state["updates"], state]:
        fit, checks = proof["fit"], proof["checks"]
        end = check_order(fit + checks, through)
        if end > state["through_ns"] or len(fit) > config["fit_windows"]:
            raise ValueError("Invalid evidence range")
        if any(information_reason(r) or len(r["rhs"]) != 18 for r in fit):
            raise ValueError("Invalid online fit information")
        if proof is state and state["frozen"] is None:
            if checks:
                raise ValueError("Checks without a candidate")
            break
        if len(fit) != config["fit_windows"] or end-fit[0]["start_ns"] > MAX_AGE_NS:
            raise ValueError("Insufficient or stale calibration evidence")
        estimate = stable_components(fit, active, stored)
        keys = eligible(estimate, config)
        if (not keys or not np.allclose(proof["frozen"]["transforms"], estimate["transforms"],
                                        rtol=0., atol=1.e-11)
                or keys != eligible(proof["frozen"], config)):
            raise ValueError("Frozen candidate differs from fitted components")
        key = committed_key(checks, keys, config)
        if proof is state:
            if key or len(checks) >= 3*config["wins"]:
                raise ValueError("Invalid pending validation")
            break
        if (not key or key != proof["component"] or key not in config["enabled"] or
                len(checks) != config["wins"]):
            raise ValueError("Missing consecutive improvements")
        active = single(active, np.asarray(proof["frozen"]["transforms"]), key)
        through = end
    return active


def solve(data, active, noise, trials, *, independent=False):
    """Full free fit, plus matched fixed-geometry tests during validation."""
    import rig_window as rw

    def optimize(rig, fixed):
        row = rw.optimize(init, rig, fixed=fixed)
        reason = solution_gate(row)
        if reason:
            raise rw.DegenerateGeometry(reason)
        return row

    failures = (rw.DegenerateGeometry, np.linalg.LinAlgError, FloatingPointError)
    try:
        primary = rw.primary_problem(data, active, noise) if independent and trials else None
        init = rw.initialize(data, active, noise, primary_init=primary)
        fit = optimize(active, False)
        if not trials:
            return fit
        if independent:
            audit = rig_holdout.evaluate(primary, data, active, trials)
            fit["holdout"] = audit
            issue = audit.get("failure")
            if not issue and audit["scale_sigma"] > rig_holdout.MAX_SCALE_SIGMA:
                issue = "weak_primary_scale"
            if issue:
                return dict(fit, current=None, trials={}, failures={"primary": issue})
        try:
            reference = optimize(active, True)
            if sum(reference["loss"]) <= 0:
                raise rw.DegenerateGeometry("zero_reference_cost")
        except failures as exc:
            # The free fit is still a new measurement, even when its matched
            # comparison is unavailable. Never count this window as a win.
            return dict(fit, current=None, trials={}, failures={"current": str(exc)})
        fit.update(current=reference["loss"], trials={}, failures={})
        for key, rig in trials.items():
            try:
                test = optimize(rig, True)
                if test["observations"] != reference["observations"]:
                    raise rw.DegenerateGeometry("mismatched_observations")
                fit["trials"][key] = test["loss"]
            except failures as exc:
                fit["failures"][key] = str(exc)
        return fit
    except failures as exc:
        return dict(failure=str(exc))


def reset(state):
    state.update(fit=[], checks=[], frozen=None)


def advance(state, span, row, event):
    """Keep fit and holdout samples disjoint, including after a promotion."""
    config = state["policy"]
    active = np.asarray(state["active"])
    frozen = state["frozen"]
    if frozen is None:
        if "failure" in row:
            return
        fit = dict(**span, info=row["info"], rhs=row["rhs"])
        state["fit"] = (state["fit"]+[fit])[-config["fit_windows"]:]
        event.update(action="fit", samples=len(state["fit"]))
        if len(state["fit"]) == config["fit_windows"]:
            estimate = stable_components(state["fit"], active, np.asarray(state["identity"]["reference"]))
            keys = eligible(estimate, config)
            event.update(components=estimate["components"], eligible=keys,
                         reason=estimate.get("reason"))
            if keys:
                state["frozen"] = estimate
                event["action"] = "freeze"
        return
    check = dict(**span)
    keys = eligible(frozen, config)
    if "failure" not in row:
        check.update(current=row["current"], trials=row["trials"])
        event.update(action="check", failures=row["failures"],
                     scores={k: assess(row["current"], v, config["gain_pct"])
                             for k, v in row["trials"].items()})
    state["checks"] = checks = state["checks"] + [check]
    event["streak"] = {k: len(streaks(checks, k, config)) for k in keys}
    key = committed_key(checks, keys, config)
    if key:
        event.update(component=key, action="monitor_pass")
        if config["enabled"]:
            proposed = single(active, np.asarray(frozen["transforms"]), key)
            proof = dict(component=key, fit=state["fit"], frozen=frozen,
                         checks=checks[-config["wins"]:])
            state.update(active=proposed.tolist(), version=state["version"]+1,
                         updates=state["updates"]+[proof])
            event["action"] = "update"
        reset(state)
    elif len(checks) >= 3*config["wins"]:
        event["expired"] = True
        reset(state)


class OnlineRig:
    """Single-writer consumer. A window belongs to one version for its entire solve."""

    def __init__(self, identity, offset_ms, row_us=19.02, config=None, path=None, cameras=None):
        self.path = Path(path) if path is not None else None
        self.cameras = cameras
        if self.path is not None and self.path.exists():
            self.state = read(self.path)
            if self.state.get("schema") not in SCHEMAS:
                raise ValueError("Expected an online calibration checkpoint")
            verify(self.state, identity, offset_ms, row_us, config or self.state["policy"])
        else:
            self.state = initial_state(deepcopy(identity), offset_ms, row_us,
                                       deepcopy(config) if config is not None else rolling_policy())
        self.window_frames = self.state["policy"].get("window_frames", 38)

    def snapshot(self):
        state = self.state
        return state["version"], np.array(state["active"])

    def _prepare(self, block):
        """Only immutable timing and camera intrinsics enter the tracking stage."""
        settings = self.state
        metrics = {}
        data = None
        reason = str(block["failure"]) if "failure" in block else motion_gate(
            block, metrics, settings["policy"].get("window_frames"), settings["offset_ms"])
        if not reason:
            if "images" in block and self.cameras is None:
                raise ValueError("Raw image input requires cameras from open_stream()")
            data = ro.tracked(block, self.cameras, settings["row_us"])
            reason = str(data["failure"]) if "failure" in data else track_gate(data, metrics)
        return metrics, reason, data if not reason else None

    def _span(self, block, source):
        if source != "live" and not source.startswith("worldcode_" + self.state["identity"]["device"] + "_"):
            raise ValueError("Wrong recording device")
        span = dict(start_ns=int(block["start_ns"]), end_ns=int(block["end_ns"]), source=source)
        if block.get("interrupted"):
            span["interrupted"] = True
        return span

    def process(self, block, source="live"):
        span = self._span(block, source)
        check_order([span], self.state["through_ns"])
        return self._integrate(span, self._prepare(block))

    def _integrate(self, span, prepared):
        """Serial writer. Pick the active geometry here, after all preceding updates."""
        state = self.state.copy()
        identity = state["identity"]
        check_order([span], state["through_ns"])
        metrics, reason, data = prepared
        event = dict(**span, action="skip", metrics=metrics, base_version=state["version"])
        median = state["schema"] == rolling.SCHEMA
        if not median and state["fit"] and span["end_ns"]-state["fit"][0]["start_ns"] > MAX_AGE_NS:
            event["expired"] = True
            reset(state)
        if not reason:
            active = np.asarray(state["active"])
            if median:
                trials = rolling.trials(state, span["end_ns"], span)
            else:
                frozen = state["frozen"]
                trials = {} if frozen is None else {
                    k: single(active, np.asarray(frozen["transforms"]), k)
                    for k in eligible(frozen, state["policy"])}
            if state["policy"].get("stereo_recovery"):
                row = rig_stereo.solve(data, active, identity["noise"], trials)
                if "epipolar" in row:
                    metrics["epipolar"] = row["epipolar"]
            elif median:
                row = solve(data, active, identity["noise"], trials, independent=True)
            else:
                row = solve(data, active, identity["noise"], trials)
            reason = row.get("failure") or information_reason(row)
            if not median and not reason:
                reason = row.get("failures", {}).get("current")
            if not reason:
                event["metrics"].update(motion_m=row["motion_m"], observations=row["observations"])
        if reason:
            row = dict(failure=reason)
            event["reason"] = reason
        if median:
            rolling.advance(state, span, row, event)
        else:
            advance(state, span, row, event)
        event["version"] = state["version"]
        counts = state["counts"].copy()
        counts[event["action"]] = counts.get(event["action"], 0) + 1
        state.update(through_ns=span["end_ns"], counts=counts, seen=state["seen"]+1, last=event)
        if self.path is not None:
            atomic_save(self.path, state)
        self.state = state
        return deepcopy(event)


def for_session(state, calibration, pair, code, start_ns, row_us):
    """Materialize the last accepted version without touching the device YAML."""
    from prepare_worldcode import matrix_to_quaternion_wxyz

    identity = ro.reference(calibration, pair)
    if (not code.startswith("worldcode_" + identity["device"] + "_")
            or start_ns <= state["through_ns"]):
        raise ValueError("Wrong device, duplicate or noncausal online rig application")
    verify(state, identity, state["offset_ms"], row_us, state["policy"])
    if not state["version"]:
        return None
    out = deepcopy(calibration)
    cameras = {s["name"]: s["calibration"] for s in out["sensors"]["camera"]}
    rig = np.asarray(state["active"])
    changed = set()
    for item in state["updates"]:
        changed.update(item["selected"] if "selected" in item else [item["component"]])
    for key in sorted(changed):
        camera, kind = key.split(".")
        k = int(camera)
        ext = cameras[identity["cameras"][k]]["Ext"]
        if kind == "rotation":
            ext["Rotation"] = matrix_to_quaternion_wxyz(rig[k, :3, :3]).tolist()
        else:
            ext["Translation"] = rig[k, :3, 3].tolist()
    return out


def open_stream(identity, offset_ms, row_us, sentinel_root, path, config=None):
    sys.path.insert(0, str(Path(sentinel_root).resolve()))
    cv2.setNumThreads(1)
    return OnlineRig(identity, offset_ms, row_us, config, path,
                     ro.cameras_for(identity, sentinel_root))


def run_recording(engine, worldcode, until_ns=None):
    """Feed the same closed windows as a live producer, in capture order."""
    state = engine.state
    resume = state.get("last", {}).get("source") == worldcode.name
    for block in ro.image_windows(worldcode, state["identity"], state["offset_ms"],
                                  window_frames=engine.window_frames):
        if until_ns is not None and block["stamps"][-1, 0] > until_ns:
            break
        if resume and block["end_ns"] <= state["through_ns"]:
            continue
        event = engine.process(block, worldcode.name)
        print("[online-rig]", json.dumps(event, allow_nan=False), flush=True)
    version, _ = engine.snapshot()
    print("[online-rig]", worldcode.name, "version", version, engine.state["counts"], flush=True)


class LiveRig:
    """Nonblocking single-producer adapter for synchronized gray image/IMU windows.

    Submit disjoint blocks. Input arrays must remain valid until the returned
    Future completes. None means the worker was overloaded and dropped a block.
    """
    def __init__(self, engine):
        from concurrent.futures import ThreadPoolExecutor
        from threading import BoundedSemaphore
        self.engine = engine
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rig")
        # Only two raw image windows may be outstanding. Buffer compact tracks
        # during more expensive fixed-geometry validations, preserving input order.
        median = engine.state["schema"] == rolling.SCHEMA
        self.tracker = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="rig-tracks")
                        if median else None)
        self.raw_slots = BoundedSemaphore(2)
        self.max_windows = min(10, engine.state["policy"]["wins"]+2) if median else 2
        self.capacity = BoundedSemaphore(self.max_windows)
        self.dropped = 0
        self.interrupted = False
        self.frames = []
        self.samples = []
        self.skip_frame = False

    def push(self, stamps_ns, images, imu_ns, gyro, accel):
        """Feed one 30 Hz triplet and new SI IMU samples through this exposure.

        Copy selected images before the camera reuses its buffers. Return a
        Future after each complete window, otherwise None.
        """
        stamps = np.asarray(stamps_ns)
        ns, g, a = map(np.asarray, (imu_ns, gyro, accel))
        if (stamps.shape != (3,) or stamps.dtype.kind != "i" or len(images) != 3
                or ns.ndim != 1 or ns.dtype.kind != "i" or g.shape != (len(ns), 3)
                or a.shape != g.shape):
            raise ValueError("Expected three camera stamps and Nx3 gyro/accel arrays")
        self.samples.append((ns.copy(), g.copy(), a.copy()))
        self.skip_frame = not self.skip_frame
        if not self.skip_frame:
            return None
        self.frames.append((stamps.copy(), [im.copy() if im is not None else None for im in images]))
        if len(self.frames) < self.engine.window_frames:
            return None
        frames, samples = self.frames, self.samples
        self.frames, self.samples = [], []
        stamps = np.stack([f[0] for f in frames])
        images = list(zip(*(f[1] for f in frames)))
        ns, g, a = [np.concatenate(v) for v in zip(*samples)]
        if not len(ns) or np.any(np.diff(ns) <= 0):
            return self._queue(dict(start_ns=int(stamps[0].min()), end_ns=int(stamps[-1].max()),
                                    failure="invalid_imu"))
        offset = int(round(self.engine.state["offset_ms"]*1.e6))
        lo = max(0, np.searchsorted(ns, stamps[0, 0]+offset)-1)
        hi = min(len(ns), np.searchsorted(ns, stamps[-1, 0]+offset)+2)
        return self.submit(stamps, images, ns[lo:hi], g[lo:hi], a[lo:hi])

    def submit(self, stamps_ns, images, imu_ns, gyro, accel):
        block = ro.image_block(np.asarray(stamps_ns), images, np.asarray(imu_ns),
                               gyro, accel, self.engine.state["offset_ms"])
        return self._queue(block)

    def _consume(self, span, prepared):
        return self.engine._integrate(span, prepared.result())

    def _queue(self, block):
        accepted = self.capacity.acquire(blocking=False)
        if accepted and self.tracker is not None and not self.raw_slots.acquire(blocking=False):
            self.capacity.release()
            accepted = False
        if not accepted:
            self.interrupted = True
            self.dropped += 1
            return None
        prepared = None
        try:
            block["interrupted"] = self.interrupted
            if self.tracker is None:
                future = self.pool.submit(self.engine.process, block)
            else:
                span = self.engine._span(block, "live")
                prepared = self.tracker.submit(self.engine._prepare, block)
                prepared.add_done_callback(lambda _: self.raw_slots.release())
                future = self.pool.submit(self._consume, span, prepared)
            self.interrupted = False
        except Exception:
            if self.tracker is not None and prepared is None:
                self.raw_slots.release()
            self.capacity.release()
            self.interrupted = True
            raise
        future.add_done_callback(lambda _: self.capacity.release())
        return future

    def close(self):
        if self.tracker is not None:
            self.tracker.shutdown(wait=True)
        self.pool.shutdown(wait=True)
