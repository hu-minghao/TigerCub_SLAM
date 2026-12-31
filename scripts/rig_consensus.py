"""Causal validation of continuously updated robust camera statistics."""
from itertools import combinations

import numpy as np

import rig_holdout
import rig_stereo
from rig_components import KEYS, assess
from rig_gates import excitation_reason
from rig_statistics import (HISTORY_NS, PLATEAU, compose, history_after, measurement,
                            statistics)

SCHEMA = "tiger-online-rig-v2"
MAX_GAP_NS = 500_000_000
VERIFY_NS = 120_000_000_000


def proposal(history, summary, config, version):
    allowed = config["enabled"] or ([rig_stereo.KEY] if config.get("stereo_recovery") else KEYS)
    centres = {k: summary[k]["centre"] for k in KEYS if k in allowed and summary[k]["ready"]}
    if not centres:
        return None
    return dict(version=version, fit=history, centres=centres, checks=[])


def controls(centres):
    """Test all within-camera subsets and the complete cross-camera proposal."""
    keys = tuple(k for k in KEYS if k in centres)
    if not keys:
        return {}
    groups = {keys}
    for index in ("1.", "2."):
        edge = tuple(k for k in keys if k.startswith(index))
        for n in range(1, len(edge)+1):
            groups.update(combinations(edge, n))
    if len(keys) > 1:
        groups.update(keys[:i]+keys[i+1:] for i in range(len(keys)))
    return {"+".join(g): g for g in sorted(groups)}


def _expired(proposal, now, config=None, span=None):
    checks = proposal["checks"]
    if (config and config.get("stereo_recovery") and len(checks) >= 3*config["wins"] and span
            and (span.get("interrupted") or span["start_ns"]-checks[-1]["end_ns"] > MAX_GAP_NS)):
        return True
    fit = proposal["fit"]
    return now-fit[-1]["end_ns"] > VERIFY_NS or now-fit[0]["start_ns"] > HISTORY_NS


def trials(state, end_ns, span=None):
    pending = state["pending"]
    if pending is None or _expired(pending, end_ns, state["policy"], span):
        return {}
    active, centres = np.asarray(state["active"]), pending["centres"]
    return {name: compose(active, centres, group) for name, group in controls(centres).items()}


def _scores(centres, check, summary, config, active):
    """Only score frozen geometry. The latest statistics may veto it, never move it."""
    if config.get("stereo_recovery"):
        return rig_stereo.assess(centres, check, summary, config, active)
    scores = {}
    minimum = config["gain_pct"]
    metric = config.get("baseline_test") == "metric"
    if "current" not in check:
        return scores
    actual = check["trials"]
    groups = controls(centres)
    for name, keys in groups.items():
        omissions = {k: "+".join(other for other in keys if k != other) for k in keys}
        # A control with incomplete ablation coverage cannot itself be promoted.
        if len(keys) > 1 and not all(v in groups for v in omissions.values()):
            continue
        if name not in actual:
            scores[name] = dict(reason="failed_trial")
            continue
        score = assess(check["current"], actual[name], minimum)
        scores[name] = score
        unstable = [k for k in keys if not summary[k]["ready"] or
                    np.linalg.norm(np.subtract(centres[k], summary[k]["centre"])) > PLATEAU[k.split(".")[1]]]
        if unstable:
            score.update(reason="median_changed", unstable=unstable)
        if metric and score["reason"] == "insufficient_gain":
            evidence = rig_holdout.baseline_evidence(check.get("holdout"), keys, keys,
                                                     check["current"], actual[name], minimum)
            if evidence:
                score.update(reason=None, baseline_evidence=evidence)
        if not score["reason"]:
            score["reason"] = rig_holdout.assess(check.get("holdout"), keys, centres, summary,
                                                 active, minimum)
        if len(keys) == 1:
            continue
        marginal = {}
        for key, other in omissions.items():
            if other not in actual or sum(actual[other]) <= 0:
                marginal[key] = None
            else:
                marginal[key] = float(100.*(1.-sum(actual[name])/sum(actual[other])))
        score["marginal_pct"] = marginal
        if not score["reason"]:
            for key, gain in marginal.items():
                if gain is not None and gain >= minimum:
                    continue
                evidence = None
                if metric and gain is not None:
                    evidence = rig_holdout.baseline_evidence(
                        check.get("holdout"), keys, [key], actual[omissions[key]], actual[name], minimum)
                if not evidence:
                    score["reason"] = "unsupported_component"
                    break
                score.setdefault("marginal_evidence", {}).update(evidence)
        # A three-way move can beat every two-way control while losing to a
        # single component. Prefer that simpler solution when this happens.
        if not score["reason"] and len(keys) > 2:
            smaller = [sum(actual[label]) for label, subset in groups.items()
                       if label in actual and len(subset) < len(keys)-1 and set(subset) < set(keys)]
            if smaller and (min(smaller) <= 0 or sum(actual[name]) > min(smaller)*(1.-minimum*.01)):
                score["reason"] = "better_subset"
    return scores


LOW_EXCITATION = ("weak_rotation", "single_axis", "weak_acceleration")
MOTION_FIELDS = ("gyro_rms", "multi_axis", "accel_span", "gyro_peak", "accel_peak")


def _verify_pause(check, config):
    if "pause" not in check:
        return
    metrics = check["pause"]
    duration = (check["end_ns"]-check["start_ns"])*1.e-9
    expected = (config["window_frames"]-1)/15.
    if (not config.get("allow_motion_pause") or check.get("interrupted")
            or any(k in check for k in ("sample", "current", "trials", "holdout", "epipolar"))
            or not .9*expected <= duration <= 1.1*expected+.1
            or set(metrics) != set(MOTION_FIELDS)
            or not all(np.isfinite(v) and v >= 0. for v in metrics.values())
            or excitation_reason(metrics) not in LOW_EXCITATION):
        raise ValueError("Invalid low-excitation interval")


def _strong_sequence(checks, config):
    """One interior IMU-only pause costs an extra validation at double gain.

    The ordinary consecutive counters are reset even on this optional path.
    A skipped visual fit, a missing profile, an overload or a second pause
    can never be excused as a brief shortage of inertial excitation.
    """
    if not config.get("allow_motion_pause"):
        return []
    size = config["wins"]+2
    rows = checks[-size:]
    if (len(rows) != size or "pause" in rows[0] or "pause" in rows[-1]
            or sum("pause" in row for row in rows) != 1
            or any(row.get("interrupted") for row in rows)
            or any(b["start_ns"]-a["end_ns"] > MAX_GAP_NS for a, b in zip(rows, rows[1:]))):
        return []
    return [row for row in rows if "pause" not in row]


def _compare(pending, check, summary, config, active):
    """Count consecutive tests of the same physical subset, never mix winners."""
    _verify_pause(check, config)
    scores = _scores(pending["centres"], check, summary, config, active)
    groups = controls(pending["centres"])
    previous = pending["checks"][-1] if pending["checks"] else None
    consecutive = (previous and not check.get("interrupted") and
                   check["start_ns"]-previous["end_ns"] <= MAX_GAP_NS)
    streak = {}
    for name in groups:
        if name in scores and not scores[name]["reason"]:
            streak[name] = 1+(previous["streak"][name] if consecutive else 0)
        else:
            streak[name] = 0
    checks = pending["checks"] + [dict(check, scores=scores, streak=streak)]
    passing = {k: checks[-config["wins"]:] for k in groups if streak[k] >= config["wins"]}
    if not passing and (strong := _strong_sequence(checks, config)):
        required = config["gain_pct"]
        if config.get("stereo_recovery"):
            required = max(required, rig_stereo.MIN_GAIN_PCT)
        for name in groups:
            if all(name in c["scores"] and not c["scores"][name]["reason"] and
                   c["scores"][name]["gain_pct"] >= 2*required for c in strong):
                passing[name] = strong

    def quality(name):
        weakest = min(c["scores"][name]["gain_pct"] for c in passing[name])
        return weakest, -len(groups[name])

    winner = max(passing, key=quality, default=None)
    return dict(pending, checks=checks), winner


def _finished(pending, summary, config):
    checks = pending["checks"]
    if len(checks) >= 3*config["wins"]:
        # A winning streak already in progress gets just enough time to finish.
        # No new streak may start beyond this budget. Deadlines and gaps still apply.
        if (not config.get("stereo_recovery") or
                len(checks)-checks[-1]["streak"][rig_stereo.KEY] >= 3*config["wins"]):
            return True
    if "sample" not in pending["checks"][-1]:
        return False
    return not any(summary[k]["ready"] and
                   np.linalg.norm(np.subtract(centre, summary[k]["centre"])) <= PLATEAU[k.split(".")[1]]
                   for k, centre in pending["centres"].items())


def advance(state, span, row, event):
    """Append each valid free solve, including solves made during a fixed-rig test."""
    active = np.asarray(state["active"])
    factory = np.asarray(state["identity"]["reference"])
    config, pending = state["policy"], state["pending"]
    sample = None if "failure" in row else measurement(row, active, span)
    history = history_after(state["fit"], sample, span["end_ns"], config)
    summary = statistics(history, active, factory, config)
    state["fit"] = history
    event.update(statistics=summary, samples=min(len(history), config["history_windows"]))
    if sample is not None:
        event.update(action="fit", observation=sample["values"])
    if pending and _expired(pending, span["end_ns"], config, span):
        pending = None
        event["expired"] = True
    if pending:
        check = dict(span)
        if (config.get("allow_motion_pause") and not span.get("interrupted") and
                event.get("reason") in LOW_EXCITATION and
                all(k in event["metrics"] for k in MOTION_FIELDS)):
            check["pause"] = {k: event["metrics"][k] for k in MOTION_FIELDS}
            event["motion_pause"] = True
        if sample is not None:
            check["sample"] = sample
            event.update(action="check", failures=row.get("failures", {}))
            if "epipolar_check" in row:
                event["epipolar_check"] = check["epipolar"] = row["epipolar_check"]
            if "holdout" in row:
                event["holdout"] = check["holdout"] = row["holdout"]
            if row.get("current") is not None:
                check.update(current=row["current"], trials=row["trials"])
        pending, winner = _compare(pending, check, summary, config, active)
        result = pending["checks"][-1]
        event.update(scores=result["scores"], streak=result["streak"],
                     candidate=pending["centres"], proposed_ns=pending["fit"][-1]["end_ns"])
        if winner:
            keys = list(controls(pending["centres"])[winner])
            mode = "consecutive" if result["streak"][winner] >= config["wins"] else "motion_pause"
            event.update(action="monitor_pass", selected=keys, validation=mode)
            if config["enabled"]:
                new = compose(active, pending["centres"], keys)
                proof = dict(pending, selected=keys, policy=config)
                state.update(active=new.tolist(), version=state["version"]+1,
                             updates=state["updates"]+[proof], fit=[])
                event["action"] = "update"
            pending = None
        elif _finished(pending, summary, config):
            event["expired"] = True
            pending = None
    elif sample is not None:
        pending = proposal(history, summary, config, state["version"])
        if pending:
            event.update(action="freeze", candidate=pending["centres"],
                         proposed_ns=span["end_ns"])
    state["pending"] = pending


def _check_fit(history, through, config):
    """Validate compact measurements without importing the VI solver."""
    end = through
    if len(history) > config["history_windows"]+config["stable_windows"]-1:
        raise ValueError("Too many rolling rig measurements")
    for record in history:
        if not end < record["start_ns"] < record["end_ns"]:
            raise ValueError("Overlapping calibration evidence")
        end = record["end_ns"]
        for k, point in record["values"].items():
            if k == rig_stereo.KEY and config.get("stereo_recovery"):
                direct = np.asarray(point.get("epipolar"))
                if direct.shape != (3,) or not np.isfinite(direct).all() or np.linalg.norm(direct) > 180.:
                    raise ValueError("Invalid epipolar measurement")
            elif "epipolar" in point:
                raise ValueError("Unexpected epipolar measurement")
            value = np.asarray(point["value"])
            if (k not in KEYS or value.shape != (1 if k.endswith(".length") else 3,) or
                    not np.isfinite(value).all() or not np.isfinite([point["sigma"], point["pull"]]).all() or
                    min(point["sigma"], point["pull"]) < 0):
                raise ValueError("Invalid camera measurement")
    if history and end-history[0]["start_ns"] > HISTORY_NS:
        raise ValueError("Stale online rig measurements")
    return end


def verify_history(state):
    """Replay the decision from saved measurements and fixed-geometry VI losses."""
    factory = active = np.asarray(state["identity"]["reference"])
    config = state["policy"]
    through = -1
    for version, proof in enumerate([*state["updates"], state["pending"]]):
        if proof is None:
            if version != state["version"]:
                raise ValueError("Missing online rig proof")
            break
        fit = proof["fit"]
        end = _check_fit(fit, through, config)
        summary = statistics(fit, active, factory, config)
        replay = proposal(fit, summary, config, version)
        if (not replay or proof["version"] != version or replay["centres"].keys() != proof["centres"].keys()
                or any(not np.allclose(v, proof["centres"][k], atol=1.e-10, rtol=0.)
                       for k, v in replay["centres"].items())):
            raise ValueError("Online median candidate differs from the observed consensus")
        history, winner, expired = fit, None, False
        for saved in proof["checks"]:
            if (winner or expired or _expired(replay, saved["end_ns"], config, saved) or
                    not end < saved["start_ns"] < saved["end_ns"]):
                raise ValueError("Invalid holdout window order or stale candidate")
            sample = saved.get("sample")
            if sample is not None:
                _check_fit([sample], end, config)
                if any(sample.get(k) != saved.get(k) for k in
                       ("start_ns", "end_ns", "source", "interrupted")):
                    raise ValueError("Holdout and statistics windows differ")
            if "current" in saved:
                if sample is None or saved["trials"].keys() - controls(proof["centres"]).keys():
                    raise ValueError("Unmatched fixed rig profiles")
                for losses in saved["trials"].values():
                    assess(saved["current"], losses, config["gain_pct"])
            end = saved["end_ns"]
            history = history_after(history, sample, end, config)
            summary = statistics(history, active, factory, config)
            check = {k: v for k, v in saved.items() if k not in ("scores", "streak")}
            replay, winner = _compare(replay, check, summary, config, active)
            if replay["checks"][-1] != saved:
                raise ValueError("Saved verdict differs from camera costs")
            expired = _finished(replay, summary, config)
        if end > state["through_ns"]:
            raise ValueError("Online evidence extends beyond the checkpoint")
        if version == state["version"]:
            if winner or expired or history != state["fit"] or end != state["through_ns"]:
                raise ValueError("Invalid pending calibration")
            break
        selected = list(controls(proof["centres"])[winner]) if winner else []
        if (proof["policy"] != config or not selected or selected != proof["selected"]
                or not set(selected).issubset(config["enabled"])):
            raise ValueError("Insufficient support for the published camera components")
        active = compose(active, proof["centres"], selected)
        through = end
    end = _check_fit(state["fit"], through, config)
    if (end > state["through_ns"] or
            (state["fit"] and state["through_ns"]-state["fit"][0]["start_ns"] > HISTORY_NS)):
        raise ValueError("Stale or future online window")
    return active
