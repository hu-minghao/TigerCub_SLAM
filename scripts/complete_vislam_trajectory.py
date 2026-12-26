#!/usr/bin/env python3
"""Complete a saved metric VIO trajectory offline. The first run stays read-only."""
import argparse
import json
from pathlib import Path
import sys
import time

from vislam_completion import data, inertial, metrics
from vislam_completion.options import parse_options


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Prepared mav0 directory")
    parser.add_argument("run", type=Path, help="Original run directory with VI states")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--mode", choices=["mono", "stereo"],
                        help="Supply the original camera mode if metadata is incomplete")
    return parse_options(parser)


def save(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")


def formatted_pair(row):
    return " / ".join(f"{row[key]:.3f}" if key in row else "n/a"
                      for key in ("ate_cm", "rpe_2s_cm"))


def retry_from_flow(plan, diagnostics):
    """Retry a failed anchored online solve once, never rank candidates by truth."""
    if (not plan or plan["source"] != "online" or plan["reinitialize"] or
            diagnostics["status"] != "rejected"):
        return False
    return any(w.get("reason") in {
        "anchor_disagreement", "insufficient_gap_coverage", "no_visual_support_in_gap",
        "insufficient_structure", "pixel_validation",
    } for w in diagnostics["windows"])


def run(args):
    start = time.monotonic()
    plan = None
    if args.recover:
        plan = data.recovery_plan(args.dataset, args.run)
        # Keep the user's arguments intact when reusing the parser in a batch.
        args = argparse.Namespace(**vars(args))
        for key in ("source", "scope", "revisit", "refit_tail_s", "reinitialize"):
            setattr(args, key, plan[key])
        print("Recovery", plan["reason"], "source", args.source, "scope", args.scope,
              "selected", plan["selected"], "online", plan["valid_online"],
              "terminal", plan["valid_terminal"], flush=True)
    job = data.load(args.dataset.resolve(), args.run.resolve(), source=args.source,
                    timeline=args.timeline, offset_s=args.imu_offset_s,
                    max_imu_ms=args.max_imu_ms, repair_status=args.repair_status, mode=args.mode,
                    edge_hold_ms=args.edge_hold_ms)
    out = args.output.resolve()
    if (any(out == src or src in out.parents or out in src.parents
            for src in (job.folder, job.dataset)) or
            (out.exists() and (not out.is_dir() or any(out.iterdir())))):
        raise ValueError("Use a separate new or empty output directory")
    filled, reasons, gaps = inertial.fill(job, args.max_extrapolation_s)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(input=job.diagnostics, source=job.source, gaps=gaps,
                  max_extrapolation_s=args.max_extrapolation_s, max_imu_ms=args.max_imu_ms,
                  repair_status=args.repair_status, runtime_s={})
    if plan:
        report["recovery"] = plan
    stages = {"original": job.original, "filled": filled}
    if job.source == "local":
        reasons = ["no_metric_anchor"]*len(job.time)
        print(f"No metric anchor for {len(job.time)} frames. "
              "VIBA will use a new local origin and heading.", flush=True)
    else:
        data.save_trajectory(out / "filled", job, filled)
    data.save_audit(out / "completion.csv", job, filled, filled, reasons, {})
    report["runtime_s"]["fill"] = time.monotonic()-start
    report["coverage"] = {k: metrics.coverage(job, s) for k, s in stages.items()}
    save(out / "report.json", report)
    if job.source != "local":
        print(f"Poses ({job.source}, {job.diagnostics['timeline']})",
              report["coverage"]["original"]["frames"], "->",
              report["coverage"]["filled"]["frames"], "/", len(job.time), flush=True)
    if args.viba:
        from vislam_completion.viba import optimize
        if job.info.get("mode") is None:
            raise ValueError("Unknown first-pass camera mode. Supply --mode mono or --mode stereo.")
        start = time.monotonic()
        refined, support, diagnostics = optimize(job, filled, args.scope, args.features,
                                                args.refit_tail_s, args.revisit, args.reinitialize)
        if retry_from_flow(plan, diagnostics):
            # Do not reuse a rejected state or relax the validation thresholds.
            # Save the unsuccessful attempt even if the second solve is interrupted.
            plan["rejected_viba"] = diagnostics
            plan["retry"] = "reinitialize_from_flow"
            report["runtime_s"]["rejected_viba"] = time.monotonic() - start
            save(out / "report.json", report)
            print("Anchored VIBA rejected. Retrying from optical flow and IMU.", flush=True)
            refined, support, diagnostics = optimize(
                job, filled, "all", args.features, revisit_enabled=True, reinitialize=True)
        report["runtime_s"]["viba"] = time.monotonic() - start
        report["viba"] = diagnostics
        if diagnostics["accepted"]:
            data.save_trajectory(out / "viba", job, refined)
            data.save_audit(out / "completion.csv", job, filled, refined, reasons, support)
            stages["viba"] = refined
            report["coverage"]["viba"] = metrics.coverage(job, refined)
        print("VIBA", diagnostics["status"], "windows",
              f"{diagnostics['accepted']}/{diagnostics['requested']}", flush=True)
        for window in diagnostics["windows"]:
            if not window["accepted"]:
                print(f"  [{window['begin']}, {window['end']})",
                      window["reason"], "(no local trajectory)" if job.source == "local"
                      else "(retaining IMU fill)", flush=True)
        if diagnostics["accepted"]:
            c = report["coverage"]["viba"]
            print("Added poses with visual support", f"{c['added_visual']}/{c['added']}",
                  "verified revisit pixels", diagnostics["revisit_inliers"], flush=True)
        save(out / "report.json", report)
    if args.evaluate:
        report["accuracy"] = metrics.evaluate(job, stages)
        save(out / "report.json", report)
        for k, values in report["accuracy"].items():
            print(k, "ATE / 2 s RPE (cm)", "  ".join(
                f"{name} {formatted_pair(row)}" for name, row in values.items()))
    print(out / "report.json")
    if args.viba and report["viba"]["status"] == "rejected":
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run(arguments()))
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as exc:
        sys.exit(f"Completion failed: {exc}")
