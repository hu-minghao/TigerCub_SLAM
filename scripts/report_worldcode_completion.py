#!/usr/bin/env python3
"""Summarize a WorldCode offline completion batch without rerunning the solver."""
import argparse
import json
from pathlib import Path
from statistics import median

from report_worldcode_mocap import acquisition, percent, percentile90, write_csv


def collect(folder):
    manifest = json.loads((folder / "completion_batch.json").read_text())
    runs = Path(manifest["runs"])
    for path in sorted(folder.glob("*.completion.json")):
        record = json.loads(path.read_text())
        name = path.name[:-len(".completion.json")]
        metrics = runs / (name + ".metrics.json")
        first = json.loads(metrics.read_text()) if metrics.exists() else {}
        stamp = acquisition(record["name"])
        row = dict(date=str(stamp.date()), time=str(stamp.time()), key=name, **record)
        row["first_pass_visual_continuous"] = first.get("visual_continuous")
        row["selected"] = record.get("original_selected")
        row.setdefault("post_frames", record.get("viba_frames", record.get("filled_frames", 0)))
        for suffix in ("coverage_pct", "continuous_s"):
            row["post_"+suffix] = record.get("viba_"+suffix, record.get("filled_"+suffix))
        if row["selected"] is None:
            # Failures with no metric anchor contribute to the denominator
            # when the corresponding selected/camera time axis is known.
            camera = "camera" in manifest["options"]
            row["selected"] = first.get("raw_frames" if camera else "selected")
        status = row.get("optimization")
        row["accepted"] = status == "accepted"
        row["complete"] = row.get("remaining") == 0
        row["all_added_visual"] = bool(row["complete"] and row.get("added") and
                                        row["added"] == row.get("added_visual"))
        row["accepted_complete"] = row["accepted"] and row["complete"]
        row["with_revisit"] = bool(row.get("revisit_inliers"))
        row["score_available"] = bool(row["accepted"] and row.get("viba_all_pairs_2s")
                                      and row.get("viba_all_ate_cm") is not None
                                      and row.get("viba_all_rpe_2s_cm") is not None)
        row["full_truth"] = bool(row["score_available"] and
                                 row["viba_all_frames"] == row["viba_frames"])
        row["meets_1_5cm"] = bool(row["full_truth"] and row["complete"] and
                                  max(row["viba_all_ate_cm"], row["viba_all_rpe_2s_cm"]) < 1.5)
        # Automatic runs usually skip an already complete terminal estimate.
        # Count it in the delivered outputs, never as a successful VIBA.
        row["unchanged_complete"] = bool(record.get("ok") and row["complete"] and
            status == "no_eligible_intervals" and row["selected"] and
            row.get("original_frames") == row["selected"] and not row.get("added"))
        row["usable_complete"] = bool(record.get("ok") and
                                      (row["unchanged_complete"] or row["accepted_complete"]))
        prefix = "original_all_" if row["unchanged_complete"] else "viba_all_"
        for key in ("frames", "pairs_2s", "ate_cm", "rpe_2s_cm"):
            row["usable_" + key] = row.get(prefix + key) if row["usable_complete"] else None
        row["usable_scored"] = bool(row["usable_pairs_2s"] and row["usable_ate_cm"] is not None and
                                     row["usable_rpe_2s_cm"] is not None)
        row["usable_full_truth"] = bool(row["usable_scored"] and
                                        row["usable_frames"] == row["selected"])
        row["usable_meets_1_5cm"] = bool(row["usable_full_truth"] and
            max(row["usable_ate_cm"], row["usable_rpe_2s_cm"]) < 1.5)
        yield row


def summarize(rows):
    def total(field):
        return sum(r.get(field) or 0 for r in rows)

    measured = [r for r in rows if r.get("selected") is not None]
    selected = sum(r["selected"] for r in measured)
    status = [r.get("optimization") for r in rows]
    result = dict(records=len(rows), first_pass_continuous=total("first_pass_continuous"),
                  first_pass_completed=total("first_pass_completed"),
                  with_anchor=sum(bool(r.get("original_frames")) for r in rows),
                  with_additions=sum(bool(r.get("added")) for r in rows),
                  terminal=sum(r.get("source") == "terminal" for r in rows),
                  online=sum(r.get("source") == "online" for r in rows),
                  local=sum(r.get("source") == "local" for r in rows),
                  edge_frames=total("edge_frames"),
                  edge_cases=sum(bool(r.get("edge_frames")) for r in rows),
                  retried=sum(bool(r.get("recovery_retry")) for r in rows),
                  retry_accepted=sum(bool(r.get("recovery_retry")) and r["accepted"] for r in rows),
                  accepted=total("accepted"), rejected=status.count("rejected"),
                  partial=status.count("partial"), skipped=status.count("no_eligible_intervals"),
                  accepted_complete=total("accepted_complete"), with_revisit=total("with_revisit"),
                  revisit_inliers=total("revisit_inliers"),
                  failed=sum(not r["ok"] for r in rows),
                  complete=total("complete"), all_added_visual=total("all_added_visual"),
                  known_inputs=len(measured), selected=selected, added=total("added"),
                  added_visual=total("added_visual"), original_s=total("original_continuous_s"),
                  filled_s=total("filled_continuous_s"), post_s=total("post_continuous_s"),
                  scored=total("score_available"),
                  full_truth=total("full_truth"), meets_1_5cm=total("meets_1_5cm"))
    for key in ("unchanged_complete", "usable_complete", "usable_scored",
                "usable_full_truth", "usable_meets_1_5cm"):
        result[key] = total(key)
    for key in ("original", "filled", "post"):
        count = sum(r.get(key+"_frames", 0) for r in measured)
        result[key+"_frames"] = count
        result[key+"_pct"] = percent(count, selected)
    # Unpaired accuracy also covers local reconstructions without an input
    # trajectory. Keep it separate from the before/after comparison.
    for metric in ("ate_cm", "rpe_2s_cm"):
        values = [r["viba_all_"+metric] for r in rows if r["score_available"]]
        result["scored_"+metric+"_median"] = median(values) if values else None
        result["scored_"+metric+"_p90"] = percentile90(values) if values else None
        outputs = [r["usable_"+metric] for r in rows if r.get("usable_scored")]
        result["usable_"+metric+"_median"] = median(outputs) if outputs else None
        result["usable_"+metric+"_p90"] = percentile90(outputs) if outputs else None
    # Keep matched populations for all medians and improvement counts.
    for group, before, after in (("all", "filled_all", "viba_all"),
                                 ("added", "filled_added", "viba_added"),
                                 ("shared", "original_shared", "viba_shared")):
        for metric in ("ate_cm", "rpe_2s_cm"):
            left, right = before+"_"+metric, after+"_"+metric
            eligible = [r for r in rows if r["accepted"] and r.get(left) is not None
                        and r.get(right) is not None]
            label = group+"_"+metric
            result[label+"_n"] = len(eligible)
            result[label+"_improved"] = sum(r[left] > r[right] for r in eligible)
            for key in (left, right):
                values = [r[key] for r in eligible]
                result[key+"_median"] = median(values) if values else None
                result[key+"_p90"] = percentile90(values) if values else None
    return result


def groups(rows):
    for date in sorted({r["date"] for r in rows}) + ["all"]:
        by_date = [r for r in rows if date in ("all", r["date"])]
        for mode in sorted({r["mode"] for r in by_date}) + ["all"]:
            for hand in ("lh", "rh", "all"):
                batch = [r for r in by_date if mode in ("all", r["mode"])
                         and hand in ("all", r["hand"])]
                if batch:
                    yield dict(date=date, mode=mode, hand=hand, **summarize(batch))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Output of run_worldcode_completion.py")
    args = p.parse_args()
    rows = list(collect(args.folder))
    if not rows:
        p.error("No completed cases")
    dest = args.folder / "statistics"
    dest.mkdir(exist_ok=True)
    write_csv(dest / "cases.csv", rows)
    summary = list(groups(rows))
    write_csv(dest / "summary.csv", summary)
    for source in ("terminal", "online", "local"):
        subset = [r for r in rows if r.get("source") == source]
        if subset:
            write_csv(dest / (source+".csv"), groups(subset))
    print(json.dumps(summary[-1], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
