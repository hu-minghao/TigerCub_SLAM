#!/usr/bin/env python3
"""Replay a WorldCode main_mocap list, keeping records of failures as well as scores.

The OSS cache contains oss/<worldcode name>/{datacore_data,datacore_record}
and calib/YYYYMMDD.yaml.  Only one pair per worker is unpacked at a time.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import yaml

import evaluate_worldcode as wc

ROOT = Path(__file__).resolve().parents[1]
HANDS = {"lh": ("left-hand", "camera-rtsp-ll-hand"),
         "rh": ("right-hand", "camera-rtsp-rl-hand")}


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def index(dataset):
    names = [n.strip() for n in (dataset / "main_mocap.txt").read_text().splitlines()
             if n.strip() and not n.lstrip().startswith("#")]
    spec = yaml.safe_load((dataset / "dataset.yaml").read_text())
    if len(names) != spec["sets"]["main_mocap"] or len(set(names)) != len(names):
        raise ValueError("Wrong main_mocap size or duplicate episode")
    sources = {r["worldcode_name"]: r for r in rows(dataset / "source_manifest.csv")}
    truth = {(r["worldcode_name"], r["camera"]): r["gt_relative_path"]
             for r in rows(dataset / "gt_index.csv")}
    records = []
    for i, name in enumerate(names, 1):
        if name not in sources or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid episode {name}")
        source = sources[name]
        root = (dataset / spec["gt_roots"][source["source"]]).resolve()
        record = dict(id=i, name=name, url=source["storage_url"], source=source["source"],
                      duration_s=source.get("duration_s", ""))
        for hand, (_, camera) in HANDS.items():
            relative = truth.get((name, camera))
            if not relative:
                raise ValueError(f"Missing truth for {name} {camera}")
            path = root / relative
            if not path.is_file():
                # One exported 1030 directory spells "Data YYYY" as "Data-YYYY".
                path = root / str(relative).replace(" ", "-")
            if (root not in path.resolve().parents or not path.is_file()
                    or path.stat().st_size == 0):
                raise ValueError(f"Invalid truth for {name} {camera}: {path}")
            record[hand] = str(path)
        records.append(record)
    return records


def truth_intervals(dataset):
    folder = dataset / "state_groundtruth_estimate0"
    times = np.loadtxt(folder / "data.csv", delimiter=",", usecols=0, dtype=np.int64, ndmin=1)
    if len(times) < 2 or not (np.diff(times) > 0).all():
        raise ValueError("Missing or unordered mocap samples")
    gaps = np.flatnonzero(np.diff(times) > 50_000_000)
    if len(gaps):
        with (folder / "coverage.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["start_ns", "end_ns"])
            writer.writerows((part[0], part[-1]) for part in np.split(times, gaps + 1))
    return len(gaps)


def tracking_support(budgets):
    """Count observations, never distinct landmarks or pixels in a fixed ROI."""
    if not budgets or "range_known" not in budgets[0]:
        return {}
    counts = Counter()
    stages = ("rotated_flow_added", "temporal_corners", "temporal_forward",
              "temporal_triangulated", "temporal_verified")
    for row in budgets:
        for field in stages:
            counts[field] += int(row[field])
        if "temporal_combined" in row:
            combined = int(row["temporal_combined"])
            if combined not in (0, 1) or (combined and int(row["temporal_verified"]) <= 0):
                raise ValueError(f"Inconsistent temporal recovery at frame {row['frame']}")
            counts["temporal_combined_frames"] += combined
        if "candidates_before" in row:
            before = int(row["candidates_before"])
            carried = int(row["candidates_carried"])
            after = int(row["candidates_after"])
            dominated = int(row["near_dominated"])
            refit = int(row["background_refit"])
            if not (0 <= carried <= min(before, after) and 0 <= refit <= dominated <= 1):
                raise ValueError(f"Inconsistent candidate counts at frame {row['frame']}")
            counts.update(candidates_before=before, candidates_carried=carried,
                          candidates_added=after - carried,
                          near_dominated_frames=dominated, background_refits=refit,
                          history_added=int(row["history_added"]))
            if "candidates_recovered" in row:
                recovered = int(row["candidates_recovered"])
                if not 0 <= recovered <= before:
                    raise ValueError(f"Invalid candidate recovery count at frame {row['frame']}")
                counts["candidates_recovered"] += recovered
        total = int(row["flow_reference"])
        # A bridge reference, or an as-yet unscaled monocular map, cannot
        # yield a fair comparison of the two range groups.
        if not total or int(row["range_known"]) != total:
            continue
        near = int(row["near_reference"])
        flow = int(row["flow_tracked"])
        near_flow = int(row["near_flow"])
        near_kept = int(row["near_after_prefilter"])
        kept = flow - int(row["track_prefilter_rejected"])
        if not (0 <= near_kept <= near_flow <= near <= total and
                0 <= kept - near_kept <= flow - near_flow <= total - near):
            raise ValueError(f"Inconsistent range counts at frame {row['frame']}")
        counts.update(range_frames=1, near_reference=near, near_flow=near_flow,
                      near_after_prefilter=near_kept, near_tracked=int(row["near_tracked"]),
                      far_reference=total - near, far_flow=flow - near_flow,
                      far_after_prefilter=kept - near_kept)
    return dict(counts)


def continuity(run):
    def read(name):
        path = run / (name + ".csv")
        return rows(path) if path.is_file() else []

    def cost(value):
        if not value:
            return None
        number = float(value)
        return number if np.isfinite(number) else None

    selected = [int(r["timestamp_ns"]) for r in read("image_selection")]
    progress, vi = read("progress"), read("vislam")
    online = [int(r["timestamp_ns"]) for r in read("online_poses")]
    starts = [int(r["timestamp_ns"]) for r in vi if r["status"] == "initialized"]
    initialized = starts[0] if starts else None
    first = selected.index(starts[0]) if starts and starts[0] in selected else None
    vi_status = Counter(r["status"] for r in vi)
    visual = Counter(r["status"] for r in progress)
    cuts, detail = wc.vio.run_continuity(run)
    segments = detail.get("segment_count", 0)
    summary = run / "run.json"
    manifest = json.loads(summary.read_text()) if summary.exists() else {}
    complete = bool(manifest.get("completed"))
    joint = read("multiview")
    refinement = joint[-1] if joint else {}
    seed_path = run / "monocular_initialization.json"
    seed = json.loads(seed_path.read_text()) if seed_path.exists() else {}
    # A visual hypothesis can be verified on later exposures before the
    # pipeline replays the accepted pair. Count actual requests only, never
    # speculative decoding or poses added by terminal refinement.
    requested = seed.get("last_requested_frame")
    first_input_s = first_online_wall_s = None
    if selected and online and isinstance(requested, int) and 0 <= requested < len(selected):
        first_input_s = (max(selected[requested], online[0]) - selected[0]) * 1e-9
    origin_ns = seed.get("seed_start_steady_ns")
    if online and isinstance(origin_ns, int):
        for event in read("frontend_timeline"):
            if int(event["timestamp_ns"]) == online[0] and event.get("published_steady_ns"):
                first_online_wall_s = (int(event["published_steady_ns"]) - origin_ns) * 1e-9
                break
    last = progress[-1] if progress else {}
    end = int(last.get("timestamp_ns", -1))
    good_end = bool(selected and end == selected[-1] and last["valid"] == "1"
                    and last["status"] not in ("lost", "imu_bridge", "imu_supported"))
    exact = first is not None and selected[first:] == online
    imu_gaps = [int(r["timestamp_ns"]) for r in vi if r["status"] == "imu_gap"]
    late_gaps = sum(initialized is not None and t >= initialized for t in imu_gaps)
    continuous = (complete and good_end and exact and not cuts and segments == 1 and not late_gaps
                  and not vi_status["visual_timeout"] and not visual["relocalized"]
                  and not visual["lost"] and len(starts) == 1)
    # Some monocular seeds verify only a subset of the intervening
    # exposures. Measure live tracking starting at the second seed image.
    # Retain the start time and coverage so a late start stays visible.
    start = seed.get("second_frame", 0)
    valid_start = isinstance(start, int) and 0 <= start < len(selected)
    expected = selected[start:] if valid_start else selected
    visual_start = expected[0] if valid_start else None
    live = [r for r in progress if visual_start is not None and
            int(r["timestamp_ns"]) >= visual_start]
    observed = [r for r in live if r["valid"] == "1" and
                r["status"] not in ("imu_bridge", "imu_supported", "lost", "relocalized")]
    counts = [int(r["observations"]) for r in observed if r.get("observations")]
    missing = Counter(expected) - Counter(int(r["timestamp_ns"]) for r in observed)
    visual_exact = bool(live and
                        [int(r["timestamp_ns"]) for r in live] == expected and
                        len(observed) == len(live))
    initial_cost = cost(refinement.get("initial_cost"))
    final_cost = cost(refinement.get("final_cost"))
    # A short local window rebuild can retain the same published metric
    # segment. Record both events without counting them as the same failure.
    last_fused = bool(vi and int(vi[-1]["timestamp_ns"]) == end and
                      vi[-1]["status"] == "fused")
    streak = longest = local_resets = 0
    anchor = None
    unfused_ns = 0
    for r in vi:
        stamp = int(r["timestamp_ns"])
        if r["status"] in ("initialized", "fused"):
            anchor = stamp
            streak = 0
        elif anchor is not None:
            local_resets += r.get("states") == "0"
            streak += 1
            longest = max(longest, streak)
            unfused_ns = max(unfused_ns, stamp - anchor)
    retries = [r for r in vi if int(r.get("retry_checked", 0)) > 0]
    return dict(completed=complete, continuous=continuous, end_tracked=good_end,
                visual_continuous=bool(continuous and visual_exact),
                visual_start_s=(visual_start - selected[0]) / 1e9 if live else None,
                visual_live_frames=len(live), visual_observed_frames=len(observed),
                visual_missing_frames=sum(missing.values()),
                visual_min_tracks=min(counts, default=None),
                visual_p10_tracks=float(np.percentile(counts, 10)) if counts else None,
                seed=seed.get("model"), seed_anchor=seed.get("anchor_frame"),
                seed_frame=seed.get("second_frame"), seed_tracks=seed.get("verified_tracks"),
                seed_history=seed.get("verified_history"),
                seed_last_requested=requested, seed_wall_ms=seed.get("visual_wall_ms"),
                first_input_s=first_input_s, first_online_wall_s=first_online_wall_s,
                last_fused=last_fused, local_resets=local_resets,
                imu_gaps_before_init=len(imu_gaps) - late_gaps, imu_gaps_after_init=late_gaps,
                retry_frames=len(retries), retry_fused=sum(r["status"] == "fused" for r in retries),
                retry_removed=sum(int(r.get("retry_removed", 0)) for r in retries),
                retry_reanchored=sum(int(r.get("retry_reanchored", 0)) for r in retries),
                inertial_ba=bool(manifest.get("inertial_ba")),
                terminal_solver=manifest.get("inertial_solver"),
                # The inertial trajectory includes interpolated/refined
                # exposures outside the actual multiview parameter set.
                terminal_states=len(read("inertial_states")),
                terminal_joint_states=int(refinement.get("states", 0)),
                terminal_joint_pixels=int(refinement.get("pixels", 0)),
                terminal_accepted_steps=int(refinement.get("accepted_steps", 0)),
                terminal_initial_cost=initial_cost, terminal_final_cost=final_cost,
                terminal_cost_decreased=(final_cost < initial_cost
                                         if final_cost is not None and initial_cost is not None
                                         else None),
                terminal_stages=len(joint), terminal_last_stage=refinement.get("stage"),
                terminal_solve_s=sum(float(r.get("solve_s", 0)) for r in joint),
                terminal_refined=bool(complete and manifest.get("inertial_ba")
                                      and refinement.get("stage") == "refinement"
                                      and initial_cost is not None and final_cost is not None
                                      and final_cost <= initial_cost
                                      and int(refinement.get("states", 0)) > 0
                                      and int(refinement.get("pixels", 0)) > 0),
                loop_closures=manifest.get("global_loop_closures_accepted"),
                loop_verified=manifest.get("metric_loop_verified"),
                loop_accepted=manifest.get("metric_loop_accepted"),
                longest_unfused_ms=unfused_ns * 1e-6,
                selected=len(selected), last_frame=selected.index(end) if end in selected else -1,
                initialized_s=(initialized - selected[0]) / 1e9 if first is not None else None,
                first_s=(online[0] - selected[0]) / 1e9 if online and selected else None,
                online_frames=len(online), stream_complete=exact,
                online_coverage_pct=100 * len(online) / len(selected) if selected else 0,
                segments=segments, initializations=len(starts), imu_bridge=vi_status["imu_bridge"],
                imu_supported=visual["imu_supported"], timeout=vi_status["visual_timeout"],
                rejected=vi_status["visual_rejected"], longest_unfused=longest,
                relocalized=visual["relocalized"], recovered=visual["temporal_recovery"],
                **tracking_support(read("tracking_budget")))


def summarize(meta, run, online_only):
    stats = continuity(run)
    if stats["completed"]:
        try:
            report = wc.evaluate(meta, run, online_only=online_only)
            stats["backfilled"] = report.get("backfilled", 0)
            for kind in ("online", "final"):
                stats.update({kind + "_" + k: v for k, v in report.get(kind, {}).items()})
            stats.update({k: v for k, v in report["frontend"].items() if k != "exposure_timing"})
        except (OSError, KeyError, ValueError, IndexError) as error:
            stats["score_error"] = str(error)
    return stats


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                                    default=lambda x: x.item()) + "\n")
    temporary.replace(path)


def write_csv(path, records):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def freeze_inputs(args):
    # A replay can last for hours. Isolate it from incremental builds and
    # edits to the live launch profile, and verify the inputs on resume.
    files = {Path("tiger_vslam"): args.binary}
    if getattr(args, "imu_correction", None):
        files[Path("imu_correction.yaml")] = args.imu_correction
    for name in ("scripts/run_vislam_accuracy.sh", "config/vislam-worldcode-fisheye.yaml",
                 "config/vislam-worldcode-fisheye-mono.yaml", "scripts/prepare_worldcode.py"):
        files[Path(name)] = ROOT / name
    for channel in ("ll", "lr", "rl", "rr"):
        mask = Path(f"config/fisheye_masks/ISuit-V3/camera-rtsp-{channel}-hand.png")
        files[mask] = ROOT / mask
    # A calibration experiment must never alter the remaining runs of a
    # batch in progress. Capture every date so a partial run can be extended.
    for source in sorted((args.cache / "calib").glob("????????.yaml")):
        if source.stem.isdigit() and source.is_file():
            files[Path("calib") / source.name] = source
    fingerprints = {str(dst): hashlib.sha256(src.read_bytes()).hexdigest()
                    for dst, src in files.items()}
    settings = dict(binary=str(args.binary), sha256=fingerprints["tiger_vslam"],
                    online_only=args.online_only, left_ms=args.left_ms, right_ms=args.right_ms,
                    dataset=str(args.dataset.resolve()), cache=str(args.cache),
                    inputs=fingerprints)
    # Preserve the manifest of existing headless batches on resume.
    if getattr(args, "gui", False):
        settings.update(gui=True, exit_on_finish=args.exit_on_finish)
    manifest = args.output / "batch.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Existing batch uses different inputs or settings. Pick a fresh output.")
    inputs = args.output / "inputs"
    for dst, src in files.items():
        target = inputs / dst
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != fingerprints[str(dst)]:
            raise ValueError(f"Batch input changed: {target}")
    save(manifest, settings)
    args.binary = inputs / "tiger_vslam"
    args.scripts = inputs / "scripts"


def decode(args, record, hand, scratch, meta, *, monocular_only=False, truth=None):
    """Decode paired exposures with the archived rig. A reference is optional."""
    day = record["name"].split("_")[2][:10].replace("-", "")
    calibration = args.scripts.parent / "calib" / (day + ".yaml")
    raw = args.cache / "oss" / record["name"]
    if not raw.is_dir() or not calibration.is_file():
        raise FileNotFoundError(f"Check {raw} and {calibration}")
    command = [sys.executable, str(args.scripts / "prepare_worldcode.py"), "--worldcode", str(raw),
               "--pair", HANDS[hand][0], "--scale", "0.5", "--calib-yaml", str(calibration),
               "--mask-dir", str(args.scripts.parent / "config/fisheye_masks/ISuit-V3")]
    if truth is not None:
        command += ["--gt-tum", truth, "--gt-frame", "camera"]
    command += ["--out", str(scratch), "--temporary-frames"]
    if monocular_only:
        # Preserve the paired cam0 time base, including any dropped leading
        # and interior exposures, without decoding a second video into RAM.
        command += ["--monocular", "--paired-timestamps"]
    if args.imu_correction:
        command += ["--imu-correction", str(args.scripts.parent / "imu_correction.yaml")]
    with (meta / "prepare.log").open("w") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    return scratch / "mav0"


def prepare(args, record, hand, scratch, meta, *, monocular_only=False):
    dataset = decode(args, record, hand, scratch, meta,
                     monocular_only=monocular_only, truth=record[hand])
    gaps = truth_intervals(dataset)
    # Keep timestamps, calibration, IMU and GT for rescoring and standalone
    # inertial completion after the decoded PNGs have been removed.
    for filename in ("cam0/data.csv", "cam1/data.csv", "cam1/capture.csv",
                     "cam0/sensor.yaml", "cam1/sensor.yaml", "mask0.png", "mask1.png",
                     "imu0/sensor.yaml", "imu0/data.csv", "state_groundtruth_estimate0/data.csv",
                     "state_groundtruth_estimate0/coverage.csv"):
        if (dataset / filename).is_file():
            (meta / filename).parent.mkdir(exist_ok=True)
            shutil.copy2(dataset / filename, meta / filename)
    imu = np.loadtxt(dataset / "imu0/data.csv", delimiter=",", usecols=0, dtype=np.int64)
    camera = wc.euroc.read_camera_times(meta)
    info = dict(gt_gaps=gaps, raw_frames=len(camera), max_imu_ms=np.diff(imu).max() * 1e-6,
                max_camera_ms=np.diff(camera).max() * 1e-6, gt=record[hand], source=record["name"])
    save(meta / "ready.json", info)
    return dataset, info


def select_jobs(catalog, ids, hands, modes, cases=None):
    """Group the requested runs so that both modes share one image decode."""
    requested = set(cases or [])
    jobs = []
    for i in dict.fromkeys(ids):
        for hand in dict.fromkeys(hands):
            prefix = f"{i:03d}_{hand}_"
            selected = [mode for mode in dict.fromkeys(modes)
                        if not cases or prefix + mode in requested]
            if selected:
                jobs.append((catalog[i - 1], hand, selected))
                requested.difference_update(prefix + mode for mode in selected)
    if requested:
        raise ValueError("Unknown or excluded cases: " + ", ".join(sorted(requested)))
    return jobs


def run_pair(args, record, hand, modes=None):
    pair = f"{record['id']:03d}_{hand}"
    meta = args.output / "meta" / pair
    meta.mkdir(exist_ok=True, parents=True)
    info = {}
    results = []
    gui = getattr(args, "gui", False)
    modes = args.modes if modes is None else modes
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="tiger_" + pair + "_") as directory:
        dataset = None
        for mode in modes:
            run = args.output / (pair + "_" + mode)
            saved = run.with_suffix(".metrics.json")
            if args.rescore and not run.is_dir():
                if saved.exists():
                    results.append(json.loads(saved.read_text()))
                continue
            if saved.exists() and not args.rescore:
                if gui:
                    print(f"{run.name} already recorded. Use a new --output to replay.", flush=True)
                results.append(json.loads(saved.read_text()))
                continue
            result = dict(id=record["id"], name=record["name"], hand=hand, mode=mode,
                          completed=False, continuous=False)
            try:
                if args.rescore:
                    info = json.loads((meta / "ready.json").read_text())
                    if saved.exists():
                        previous = json.loads(saved.read_text())
                        for key in ("exit_code", "elapsed_s"):
                            if key in previous:
                                result[key] = previous[key]
                        # Preserve an execution failure. A successful process
                        # may have failed only during the old scoring pass.
                        if previous.get("exit_code") != 0 and "error" in previous:
                            result["error"] = previous["error"]
                else:
                    if run.exists():
                        raise FileExistsError(f"Incomplete run left intact at {run}")
                    if dataset is None:
                        if gui:
                            print(f"{pair} decoding video and preparing calibration...", flush=True)
                        dataset, info = prepare(args, record, hand, Path(directory), meta,
                                                monocular_only="stereo" not in modes)
                    offset = args.left_ms if hand == "lh" else args.right_ms
                    command = [str(args.scripts / "run_vislam_accuracy.sh"), "--worldcode", "--rolling-shutter",
                               "--image-rate-hz", "20", "--track-outliers",
                               "--rs-time-offset-ms", str(offset), "--imu-offset-s", str(offset / 1000)]
                    if mode == "mono":
                        command.append("--monocular")
                    if args.online_only:
                        command.append("--online-only")
                    if gui:
                        command.append("--gui")
                        if args.exit_on_finish:
                            command.append("--exit-on-finish")
                        print(f"{run.name} opening viewer. See {run.with_suffix('.log')}", flush=True)
                    command += [str(dataset), str(run)]
                    start = time.monotonic()
                    log_path = run.with_suffix(".log")
                    with log_path.open("w") as log:
                        print(shlex.join(command), file=log, flush=True)
                        status = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                                env=dict(os.environ, TIGER_VSLAM_BIN=str(args.binary)))
                    result.update(exit_code=status.returncode, elapsed_s=time.monotonic() - start)
                    if status.returncode:
                        lines = log_path.read_text(errors="replace").splitlines()
                        result["error"] = next((s for s in reversed(lines) if s.startswith("Error:")),
                                               lines[-1] if lines else "Empty log")
                result.update(info)
                result.update(summarize(meta, run, args.online_only))
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
                if args.rescore:
                    results.append(result)
                    print(run.name, result["error"], flush=True)
                    continue
            save(saved, result)
            results.append(result)
            print(time.strftime("%H:%M:%S"), run.name, result.get("error") or
                  ("continuous" if result["continuous"] else "check tracking"),
                  result.get("score_error", ""), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--imu-correction", type=Path,
                        help="optional device-specific corrections for prepare_worldcode.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, help="Override build[-headless]/extras/tiger_vslam")
    parser.add_argument("--gui", action="store_true", help="Open the live Qt viewer during replay")
    parser.add_argument("--exit-on-finish", action="store_true", help="Close the viewer after each run")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--ids", type=int, nargs="+", help="1-based line numbers in main_mocap")
    parser.add_argument("--cases", nargs="+", help="Exact runs, e.g. 006_lh_stereo 101_rh_mono")
    parser.add_argument("--hands", nargs="+", default=list(HANDS), choices=list(HANDS))
    parser.add_argument("--modes", nargs="+", default=["mono", "stereo"], choices=["mono", "stereo"])
    parser.add_argument("--left-ms", type=float, default=-12.25, help="IMU minus camera, ISuit-V3-01350F61")
    parser.add_argument("--right-ms", type=float, default=-13.25, help="IMU minus camera, ISuit-V3-01350F61")
    parser.add_argument("--online-only", action="store_true")
    parser.add_argument("--rescore", action="store_true", help="read saved logs and GT only")
    args = parser.parse_args()
    if args.exit_on_finish and not args.gui:
        parser.error("--exit-on-finish requires --gui")
    if args.gui and args.rescore:
        parser.error("--rescore only reads saved logs and cannot display a live replay")
    if args.binary is None:
        args.binary = ROOT / ("build" if args.gui else "build-headless") / "extras/tiger_vslam"
    args.binary, args.cache, args.output = (p.resolve() for p in (args.binary, args.cache, args.output))
    args.modes = list(dict.fromkeys(args.modes))
    catalog = index(args.dataset.resolve())
    ids = list(dict.fromkeys(args.ids or range(1, len(catalog) + 1)))
    if args.jobs < 1 or any(i < 1 or i > len(catalog) for i in ids):
        parser.error("Expected positive jobs and valid 1-based episode numbers")
    try:
        jobs = select_jobs(catalog, ids, args.hands, args.modes, args.cases)
    except ValueError as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "batch.json"
    if args.rescore:
        args.online_only = json.loads(manifest.read_text())["online_only"]
    else:
        try:
            freeze_inputs(args)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        write_csv(args.output / "index.csv", catalog)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_pair, args, *job) for job in jobs]
        results = [row for job in as_completed(futures) for row in job.result()]
    results.sort(key=lambda r: (r["id"], r["hand"], r["mode"]))
    if not results:
        parser.error("No runs match this selection")
    # A partial resume or rescore must not drop unselected runs from the table.
    all_runs = [json.loads(p.read_text()) for p in sorted(args.output.glob("*.metrics.json"))]
    write_csv(args.output / "metrics.csv", all_runs)
    completed = sum(r["completed"] for r in results)
    continuous = sum(r["continuous"] for r in results)
    print(f"Runs {len(results)}, completed {completed}, continuous {continuous}")
    return int(any(not r["continuous"] or r.get("error") or r.get("score_error") or
                   (not args.online_only and not r.get("terminal_refined")) for r in results))


if __name__ == "__main__":
    sys.exit(main())
