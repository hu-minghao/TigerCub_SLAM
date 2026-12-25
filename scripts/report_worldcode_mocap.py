#!/usr/bin/env python3
"""Report per-episode coverage and accuracy from one run_worldcode_mocap sweep.

Every input hand and VI mode has a single outcome. Never fill missing results from
a different revision. Dates are acquisition dates in the Worldcode identifiers.
"""
import argparse
import csv
from bisect import bisect_right
from datetime import datetime
import json
import math
from pathlib import Path
import re
from statistics import mean, median


MODES = ("mono", "stereo")
HANDS = ("lh", "rh")
ERRORS = ("online_ate_cm", "online_rpe_2s_cm", "final_ate_cm", "final_rpe_2s_cm")
STAMP = re.compile(r"_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})(?:_|$)")


def acquisition(name):
    match = STAMP.search(name)
    if not match:
        raise ValueError(f"Missing acquisition date in {name}")
    return datetime.strptime(match.group(1), "%Y-%m-%d-%H-%M-%S")


def percent(part, total):
    return 100 * part / total if total else None


def failure_reason(item):
    if item.get("continuous"):
        return "continuous"
    if item.get("timeout"):
        return "timeout"
    if item.get("relocalized"):
        return "relocalized"
    if item.get("imu_gaps_after_init"):
        return "imu_gap"
    if not item.get("completed"):
        msg = item.get("error", "").lower()
        if any(k in msg for k in ("tracking", "relocalization", "recovery")):
            return "lost" if item.get("initializations") else "before_vi"
        if "initializ" in msg or "three-view" in msg:
            return "init"
        return "incomplete"
    if item.get("segments") != 1 or item.get("initializations") != 1:
        return "segment"
    if not item.get("end_tracked"):
        return "tail"
    return "gap"


def summarize_case(base, raw):
    if raw is None:
        return dict(base, measured=False, status="pending")
    selected = int(raw.get("selected") or 0)
    online = int(raw.get("online_frames") or 0)
    final = int(raw.get("final_output") or 0)
    # A failure before preparation does not create an empty measured trajectory.
    # A failed tracker with a known input length contributes its actual prefix.
    if not (0 <= online <= selected and 0 <= final <= selected):
        raise ValueError(f"Invalid coverage counts for {base['key']}")
    good = bool(raw.get("continuous"))
    if good and (not raw.get("completed") or not selected or not online):
        raise ValueError(f"Continuous result lacks an online trajectory for {base['key']}")
    row = dict(base, measured=True, status=failure_reason(raw), selected=selected,
               online_frames=online, final_frames=final,
               online_coverage_pct=percent(online, selected),
               final_coverage_pct=percent(final, selected), success=good)
    for field in ("completed", "visual_continuous", "terminal_refined", "first_s",
                  "initialized_s", "first_input_s", "first_online_wall_s",
                  "final_first_s", "online_scored", "final_scored", "segments",
                  "initializations", "imu_bridge", "imu_supported", "visual_missing_frames",
                  "local_resets", "timeout", "relocalized", "rejected", "online_pairs",
                  "final_pairs", "online_complete", "final_complete", "terminal_joint_states",
                  "terminal_joint_pixels", "error", "score_error") + ERRORS:
        row[field] = raw.get(field)
    # Accuracy statistics compare a common set of single-segment trajectories
    # with usable truth. Report full GT overlap separately. A trimmed truth
    # interval may yield a score but cannot pass the affected accuracy gate.
    row["scored"] = bool(good and raw.get("online_pairs") and raw.get("final_pairs")
                         and not raw.get("score_error")
                         and all(row[k] is not None and math.isfinite(row[k]) for k in ERRORS))
    row["full_truth"] = bool(row["scored"] and raw.get("online_complete")
                             and raw.get("final_complete"))
    for label, size in (("online", online), ("final", final)):
        matched = raw.get(label + "_scored")
        row[label + "_truth_pct"] = percent(matched, size) if matched is not None else None
    row["online_pass"] = bool(row["scored"] and row["online_complete"]
                              and max(row[k] for k in ERRORS[:2]) < 2.)
    row["final_pass"] = bool(row["scored"] and row["final_complete"]
                             and max(row[k] for k in ERRORS[2:]) < 1.5)
    row["all_pass"] = bool(row["online_pass"] and row["final_pass"]
                           and row["terminal_refined"] is not False)
    return row


def coverage_ns(times, reported, cuts=()):
    """Count adjacent, valid camera intervals. Never span a missing exposure or a restart."""
    if any(t <= s for s, t in zip(times, times[1:])):
        raise ValueError("The selected camera clock must be strictly increasing")
    if not set(reported).issubset(times):
        raise ValueError("Pose output contains an unselected timestamp")
    cuts = sorted(set(cuts))
    covered = longest = streak = 0
    for a, b in zip(times, times[1:]):
        if (a in reported and b in reported and b - a <= 100_000_000 and
                bisect_right(cuts, a) == bisect_right(cuts, b)):
            streak += b - a
            covered += b - a
            longest = max(longest, streak)
        else:
            streak = 0
    return covered, longest


def _columns(path, names):
    if not path.is_file():
        return
    with path.open(newline="") as f:
        lines = csv.reader(f)
        header = next(lines, [])
        if not header:
            return
        indices = [header.index(k) for k in names]
        for r in lines:
            yield tuple(r[i] for i in indices)


def durations(run, row):
    times = [int(t) for t, in _columns(run / "image_selection.csv", ["timestamp_ns"])]
    if len(times) != row["selected"]:
        raise ValueError(f"Mismatched number of camera timestamps in {run}")
    if len(times) < 2:
        return {}
    cuts = set()
    previous = None
    for seg, stamp in _columns(run / "imu_odometry.csv", ["segment", "last_update_ns"]):
        if previous is not None and seg != previous:
            cuts.add(int(stamp))
        previous = seg
    previous = None
    online = set()
    for stamp, session in _columns(run / "online_poses.csv", ["timestamp_ns", "session_id"]):
        if previous is not None and session != previous:
            cuts.add(int(stamp))
        online.add(int(stamp))
        previous = session
    if len(online) != row["online_frames"]:
        raise ValueError(f"Unexpected or duplicate online timestamps in {run}")
    final = {int(stamp) for stamp, valid in
             _columns(run / "trajectory_imu.csv", ["timestamp_ns", "valid"]) if valid == "1"}
    if len(final) != row["final_frames"]:
        raise ValueError(f"Unexpected final pose count in {run}")
    # The terminal trajectory has its own global frame. Online restart
    # markers affect only the stream that published those segmented poses.
    span = times[-1] - times[0]
    result = {"input_s": span / 1e9}
    for tag, poses, resets in [("online", online, cuts), ("final", final, ())]:
        active, longest = coverage_ns(times, poses, resets)
        start = min(poses) - times[0] if poses else None
        tail = times[-1] - max(poses) if poses else None
        result[tag + "_s"] = active / 1e9
        result[tag + "_time_pct"] = percent(active, span)
        result[tag + "_longest_s"] = longest / 1e9
        result[tag + "_start_s"] = start / 1e9 if poses else None
        result[tag + "_gap_s"] = (span - start - tail - active) / 1e9 if poses else None
        result[tag + "_tail_s"] = tail / 1e9 if poses else None
    return result


def with_durations(root, rows, cache=None):
    # Key this optional read-through cache by all source files, not the batch name alone.
    saved = json.loads(cache.read_text()) if cache and cache.is_file() else {}
    updated = {}
    for row in rows:
        if not row["measured"]:
            continue
        key = row["key"]
        run = root / key
        files = [root / (key + ".metrics.json")] + [
            run / (name + ".csv") for name in ("image_selection", "imu_odometry",
                                                "online_poses", "trajectory_imu")]
        check = [str(run.resolve())] + [f.stat().st_mtime_ns if f.exists() else None
                                      for f in files]
        entry = saved.get(key, {})
        if entry.get("source") != check:
            entry = dict(source=check, fields=durations(run, row))
        row.update(entry["fields"])
        updated[key] = entry
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        temp = cache.with_suffix(".tmp")
        temp.write_text(json.dumps(updated, allow_nan=False))
        temp.replace(cache)
    return rows


def snapshot(root, modes=MODES):
    with (root / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
        catalog = list(csv.DictReader(stream))
    if not catalog or len({r["name"] for r in catalog}) != len(catalog):
        raise ValueError("Empty or duplicate input manifest")
    if not modes or len(set(modes)) != len(modes) or not set(modes).issubset(MODES):
        raise ValueError("Invalid mode list")
    files = {p.name.split(".", 1)[0]: p for p in root.glob("*.metrics.json")}
    rows = []
    for i, item in enumerate(catalog, 1):
        if int(item["id"]) != i:
            raise ValueError("Expected consecutive, one-based main_mocap identifiers")
        time = acquisition(item["name"])
        for hand in HANDS:
            for mode in modes:
                key = f"{i:03d}_{hand}_{mode}"
                base = dict(id=i, date=time.date().isoformat(), time=time.time().isoformat(),
                            name=item["name"], key=key, hand=hand, mode=mode,
                            duration_s=float(item["duration_s"]), truth=item[hand])
                path = files.pop(key, None)
                raw = json.loads(path.read_text()) if path else None
                if raw and any(raw[k] != base[k] for k in ("id", "hand", "mode")):
                    raise ValueError(f"Result identity mismatch at {path}")
                rows.append(summarize_case(base, raw))
    if files:
        raise ValueError(f"Results outside requested cohort: {sorted(files)[:3]}")
    return rows


def percentile90(values):
    """Linear interpolation between order statistics, like PERCENTILE.INC."""
    values = sorted(values)
    rank = .9 * (len(values) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    return values[lo] + (rank - lo) * (values[hi] - values[lo])


def rates(items):
    done = [r for r in items if r["measured"]]
    total = sum(r["selected"] for r in done)
    passed = sum(r["success"] for r in done)
    n = len(done)
    out = dict(planned=len(items), tested=n, pending=len(items)-n,
               completed=sum(bool(r["completed"]) for r in done),
               success=passed, success_pct=percent(passed, n),
               visual=sum(bool(r["visual_continuous"]) for r in done) if done and
               all(r["visual_continuous"] is not None for r in done) else None,
               terminal=sum(bool(r["terminal_refined"]) for r in done) if done and
               all(r["terminal_refined"] is not None for r in done) else None,
               known_lengths=sum(r["selected"] > 0 for r in done), selected=total)
    for tag in ("online", "final"):
        key = tag + "_frames"
        out[key] = sum(r[key] for r in done)
        out[tag + "_coverage_pct"] = percent(out[key], total)
    timed = [r for r in done if r.get("input_s")]
    out["timed"] = len(timed)
    out["input_s"] = sum(r["input_s"] for r in timed)
    for phase in ("online", "final"):
        active = sum(r[phase + "_s"] for r in timed)
        out[phase + "_s"] = active
        out[phase + "_mean_s"] = active / len(timed) if timed else None
        out[phase + "_time_pct"] = percent(active, out["input_s"])
    for key in ("online_pass", "final_pass", "all_pass"):
        out[key] = sum(r[key] for r in done)
    out["all_pass_pct"] = percent(out["all_pass"], n)
    return out


def by_sequence(rows):
    batches = {}
    for r in rows:
        batches.setdefault(r["id"], []).append(r)
    for subset in batches.values():
        row = {k: subset[0][k] for k in ("id", "date", "time", "name", "duration_s")}
        row.update(rates(subset))
        row["all_tested"] = row["pending"] == 0
        row["all_success"] = row["success"] == row["planned"] if row["all_tested"] else None
        for hand in HANDS:
            stats = rates([r for r in subset if r["hand"] == hand])
            for key in ("tested", "success", "success_pct", "input_s", "online_s",
                        "online_mean_s", "online_time_pct", "final_s", "final_mean_s",
                        "final_time_pct"):
                row[hand + "_" + key] = stats[key]
        for r in subset:
            prefix = r["hand"] + "_" + r["mode"] + "_"
            for k in ("status", "input_s", "online_s", "online_time_pct", "final_s", "final_time_pct",
                      "online_coverage_pct", "final_coverage_pct", "scored") + ERRORS:
                row[prefix + k] = r.get(k)
        yield row


def summary(items):
    out = rates(items)
    eligible = [r for r in items if r.get("scored")]
    out["scored"] = len(eligible)
    out["full_truth"] = sum(r["full_truth"] for r in eligible)
    for key in ERRORS:
        values = [r[key] for r in eligible]
        for label, fn in [("median", median), ("p90", percentile90), ("mean", mean)]:
            out[key + "_" + label] = fn(values) if values else None
    return out


def by_date(rows):
    for day in sorted({r["date"] for r in rows}) + ["all"]:
        subset = [r for r in rows if day == "all" or day == r["date"]]
        for mode in list(dict.fromkeys(r["mode"] for r in subset)) + ["all"]:
            for hand in ("all", "lh", "rh"):
                items = [r for r in subset if (hand == "all" or r["hand"] == hand)
                         and (mode == "all" or r["mode"] == mode)]
                if not items:
                    continue
                seq = list(by_sequence(items))
                yield dict(date=day, mode=mode, hand=hand, episodes=len(seq),
                           tested_episodes=sum(r["tested"] > 0 for r in seq),
                           complete_episodes=sum(r["all_tested"] for r in seq),
                           successful_episodes=sum(bool(r["all_success"]) for r in seq),
                           **summary(items))


def write_csv(path, records):
    records = list(records)
    fields = dict.fromkeys(key for r in records for key in r)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def export(output, rows):
    output.mkdir(parents=True, exist_ok=True)
    seq = list(by_sequence(rows))
    write_csv(output / "summary.csv", by_date(rows))
    for day in sorted({r["date"] for r in rows}) + ["all"]:
        for label, data in (("sequences", seq), ("cases", rows)):
            name = label if day == "all" else day + "_" + label
            write_csv(output / (name + ".csv"),
                      (r for r in data if day == "all" or r["date"] == day))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = snapshot(args.batch, args.modes)
    export(args.output, with_durations(args.batch, rows))


if __name__ == "__main__":
    main()
