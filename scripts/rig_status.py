"""Read-only progress report for the rolling iSuit rig, without the VI solver."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

import online_rig
import rig_components as parts
import rig_consensus
import rig_statistics
import rig_stereo


def _recovery(state, previous):
    """Report effective limits and evidence for the most recent published rotation."""
    policy = state["policy"]
    report = dict(axis_floor_deg=max(rig_stereo.MIN_AXIS_DEG, policy["minimum"]["rotation"]),
                  track_gain_pct=max(rig_stereo.MIN_GAIN_PCT, policy["gain_pct"]),
                  max_deg=rig_stereo.MAX_DEG, monitor_passes=state["counts"].get("monitor_pass", 0))
    if previous:
        checks = previous["checks"]
        count = policy["wins"]
        paused = checks[-1]["streak"][rig_stereo.KEY] < count
        accepted = checks[-(count+2 if paused else count):]
        scores = [c["scores"][rig_stereo.KEY] for c in accepted if "pause" not in c]
        report["published"] = dict(
            validation="motion_pause" if paused else "consecutive", windows=len(scores),
            min_epipolar_gain_pct=min(s["epipolar_gain_pct"] for s in scores),
            min_metric_gain_pct=min(s["metric_gain_pct"] for s in scores),
            depth_allowances=sum("bias_tolerance" in s for s in scores))
    return report


def describe(state):
    """Compute progress from this checkpoint, even immediately after a publication."""
    if state.get("schema") != rig_consensus.SCHEMA:
        raise ValueError("Expected a rolling median calibration checkpoint")
    state = deepcopy(state)
    identity, policy = state["identity"], state["policy"]
    online_rig.verify(state, identity, state["offset_ms"], state["row_us"], policy)
    active = np.asarray(state["active"])
    factory = np.asarray(identity["reference"])
    summary = rig_statistics.statistics(state["fit"], active, factory, policy)
    pending = state["pending"]
    centres = pending["centres"] if pending else {}
    checks = pending["checks"] if pending else []
    rows = {}
    for key, item in summary.items():
        k, kind = key.split(".")
        k = int(k)
        rows[key] = dict(statistics=item, enabled=key in policy["enabled"],
                         unit="deg" if kind == "rotation" else "mm",
                         frozen=centres.get(key),
                         factory_distance=parts.distance(factory[k], active[k], kind))
    trials = {}
    if pending:
        for name in rig_consensus.controls(centres):
            last = checks[-1] if checks else {}
            score = last.get("scores", {}).get(name, {})
            trials[name] = dict(streak=last.get("streak", {}).get(name, 0),
                                gain_pct=score.get("gain_pct"), reason=score.get("reason"))
    previous = state["updates"][-1] if state["updates"] else None
    applied = {key: previous["centres"][key] for key in previous["selected"]} if previous else {}
    last = state.get("last", {})
    extra = {"recovery": _recovery(state, previous)} if policy.get("stereo_recovery") else {}
    return dict(device=identity["device"], pair=identity["pair"], version=state["version"],
                seen=state["seen"], through_ns=state["through_ns"], policy=policy,
                last_action=last.get("action"), last_reason=last.get("reason"),
                failures=last.get("failures", {}), last_publication=applied,
                components=rows, checks=len(checks), trials=trials, **extra)


def vector(value):
    return "-" if value is None else ",".join(f"{x:+.4f}" for x in value)


def display(report):
    config = report["policy"]
    print(report["device"], report["pair"], f"v{report['version']}",
          f"windows={report['seen']}", f"last={report['last_action'] or '-'}",
          report["last_reason"] or "")
    print("enabled=" + (",".join(config["enabled"]) or "none (monitor only)"),
          f"minimum_samples={config['fit_windows']}", f"history={config['history_windows']}",
          f"checks={report['checks']}")
    if config.get("stereo_recovery"):
        s = report["components"]["1.rotation"]["statistics"]
        info = report["recovery"]
        print("stereo recovery", f"axis_floor={info['axis_floor_deg']:.3f}deg",
              f"min_track_gain={info['track_gain_pct']:.1f}%", f"limit={info['max_deg']:g}deg",
              f"monitor_passes={info['monitor_passes']}")
        print("current fits", "axes=" + ("".join(s.get("axes", [])) or "-"),
              "joint_deg=" + vector(s.get("joint_deg")),
              "epipolar_deg=" + vector(s.get("epipolar_deg")))
        if "published" in info:
            evidence = info["published"]
            print("last acceptance", evidence["validation"], f"windows={evidence['windows']}",
                  f"min_epipolar_gain={evidence['min_epipolar_gain_pct']:.2f}%",
                  f"min_metric_gain={evidence['min_metric_gain_pct']:.2f}%",
                  f"depth_allowances={evidence['depth_allowances']}")
    for key, delta in report["last_publication"].items():
        print("last publication", key, vector(delta), report["components"][key]["unit"])
    for key, row in report["components"].items():
        s = row["statistics"]
        eligible = "ready" if s["ready"] else ",".join(
            reason for reason in s["reasons"] if reason != s["confidence"])
        values = " ".join(f"{name}={s[name]:.4f}" for name in ("mad", "uncertainty", "threshold")
                          if name in s)
        status = f"{s['confidence']} {eligible}".rstrip()
        print(f"{key:<12} {s['samples']}/{s['total']} {status}",
              f"median={vector(s.get('centre'))}", f"frozen={vector(row['frozen'])}",
              f"factory_distance={row['factory_distance']:.4f}", values, row["unit"])
    for key, issue in report["failures"].items():
        print(key, issue)
    for name, result in report["trials"].items():
        gain = result["gain_pct"]
        print(name, f"streak={result['streak']}/{config['wins']}",
              "gain=-" if gain is None else f"gain={gain:.2f}%", result["reason"] or "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--json", action="store_true", help="Include per-component diagnostics")
    args = parser.parse_args()
    try:
        report = describe(online_rig.read(args.state))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, allow_nan=False, indent=2))
    else:
        display(report)


if __name__ == "__main__":
    main()
