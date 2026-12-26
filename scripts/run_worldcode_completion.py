#!/usr/bin/env python3
"""Reopen saved WorldCode VI runs and process them offline, one hand at a time."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import run_worldcode_mocap as batch
from vislam_completion import data
from vislam_completion.options import parse_options


def summarize(report):
    result = {"source": report["source"], "gaps": len(report["gaps"])}
    result["world_frame"] = report["input"]["world_frame"]
    result["edge_frames"] = len(report["input"].get("held_ns_by_frame", {}))
    if "recovery" in report:
        result["recovery_reason"] = report["recovery"]["reason"]
        if "retry" in report["recovery"]:
            result["recovery_retry"] = report["recovery"]["retry"]
            result["rejected_reasons"] = ",".join(
                w["reason"] for w in report["recovery"]["rejected_viba"]["windows"])
    for name, coverage in report["coverage"].items():
        result.update({name+"_"+k: v for k, v in coverage.items()})
    for name, groups in report.get("accuracy", {}).items():
        for group, row in groups.items():
            for metric in ("frames", "ate_cm", "rpe_2s_cm", "pairs_2s"):
                result[f"{name}_{group}_{metric}"] = row.get(metric)
    result.update({k+"_s": t for k, t in report.get("runtime_s", {}).items()})
    status = report.get("viba", {}).get("status", "not_requested")
    result["optimization"] = status
    result["released_tail"] = report.get("viba", {}).get("released_tail", {}).get("frames", 0)
    for key in ("optimized_frames", "revisit_inliers"):
        result[key] = report.get("viba", {}).get(key, 0)
    result["post_frames"] = result.get("viba_frames", result["filled_frames"])
    result["added"] = result["post_frames"] - result["original_frames"]
    result["remaining"] = result["filled_selected"] - result["post_frames"]
    return result


def command(args, dataset, run, target, mode=None):
    script = Path(__file__).with_name("complete_vislam_trajectory.py")
    cmd = [sys.executable, str(script), str(dataset), str(run), str(target),
           "--source", args.source, "--timeline", args.timeline,
           "--max-imu-ms", str(args.max_imu_ms), "--edge-hold-ms", str(args.edge_hold_ms),
           "--max-extrapolation-s", str(args.max_extrapolation_s)]
    if args.imu_offset_s is not None:
        cmd.extend(["--imu-offset-s", str(args.imu_offset_s)])
    if mode:
        cmd.extend(["--mode", mode])
    if args.recover:
        cmd.append("--recover")
    if args.viba:
        cmd.extend(["--viba", "--scope", args.scope, "--features", str(args.features),
                    "--refit-tail-s", str(args.refit_tail_s)])
        if args.revisit:
            cmd.append("--revisit")
        if args.reinitialize:
            cmd.append("--reinitialize")
    if args.evaluate:
        cmd.append("--evaluate")
    for status in args.repair_status:
        cmd.extend(["--repair-status", status])
    return cmd


def can_use_metadata(args, run, meta):
    """Skip video decoding for IMU-only jobs and complete selected timelines."""
    if not (meta / "imu0/data.csv").is_file() or not (meta / "cam0/data.csv").is_file():
        return False
    if not args.viba:
        return True
    selected = run / "image_selection.csv"
    terminal = run / "trajectory_imu.csv"
    if (args.scope != "gaps" or args.repair_status or args.timeline != "selected" or
            args.source == "online" or not selected.is_file() or not terminal.is_file()):
        return False
    poses = data.terminal_poses(run, data.metadata(run / "run.json"))
    available = [r["timestamp_ns"] for r in poses if r.get("valid", "1") == "1"]
    return bool(available) and available == [r["timestamp_ns"] for r in batch.rows(selected)]


def archive_index(path):
    """The archived sequence numbers are authoritative, even after the GT library moves."""
    catalog = []
    seen = set()
    for i, row in enumerate(batch.rows(path), 1):
        name = row.get("name") or ""
        parts = name.split("_")
        day = parts[2][:10].replace("-", "") if len(parts) > 2 else ""
        if (row["id"] != str(i) or name in seen or Path(name).name != name or
                len(day) != 8 or not day.isdigit()):
            raise ValueError(f"Invalid sequence at row {i} of {path}")
        seen.add(name)
        catalog.append(dict(id=i, name=name))
    if not catalog:
        raise ValueError(f"Empty sequence index: {path}")
    return catalog


def legacy_inputs(args, config, catalog):
    """Read old batches whose manifests predate the frozen daily rig files."""
    if any(key.startswith("calib/") for key in config["inputs"]):
        return {}
    dest = args.output / "preparation_inputs"
    files = {}
    for key, digest in config["inputs"].items():
        if key.startswith(("scripts/prepare_worldcode", "config/fisheye_masks/", "imu_correction.")):
            if ".." in Path(key).parts:
                raise ValueError("Invalid legacy preparation path")
            files[key] = (args.scripts.parent / key, digest)
    dates = {r["name"].split("_")[2][:10].replace("-", "") for r in catalog}
    for day in sorted(dates):
        key = f"calib/{day}.yaml"
        # An interrupted run can be resumed from its own calibration snapshot.
        src = dest / key if (dest / key).is_file() else args.cache / key
        if src.is_file():
            files[key] = (src, hashlib.sha256(src.read_bytes()).hexdigest())
    return files


def stage_legacy_inputs(args, files):
    """Use a separate preparation tree. Never add files to the first pass."""
    root = args.output / "preparation_inputs"
    for key, (src, expected) in files.items():
        target = root / key
        target.parent.mkdir(exist_ok=True, parents=True)
        if not target.exists():
            shutil.copyfile(src, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Legacy preparation input changed: {target}")
    args.scripts = root / "scripts"


def check_metadata(saved, decoded, *, monocular_only=False):
    """A calibration, video or IMU file in the cache may belong to a different run."""
    required = ["cam0/data.csv", "cam0/sensor.yaml", "imu0/sensor.yaml"]
    optional = ["imu0/data.csv", "mask0.png"]
    if not monocular_only:
        optional.extend(["cam1/data.csv", "cam1/sensor.yaml", "cam1/capture.csv", "mask1.png"])
    for key in required + [k for k in optional if (saved / k).exists()]:
        src, new = saved / key, decoded / key
        if not src.is_file() or not new.is_file() or src.read_bytes() != new.read_bytes():
            raise ValueError(f"Reconstructed data disagree with archived input: {src}")


def process(args, record, hand, modes):
    pair = f"{record['id']:03d}_{hand}"
    pending = []
    for mode in modes:
        name = pair + "_" + mode
        if not (args.runs / (name + ".metrics.json")).exists():
            continue  # do not consume a trajectory still being written
        if (args.output / (name+".completion.json")).exists():
            continue
        pending.append(mode)
    if not pending:
        return
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="post_"+pair+"_") as tmp:
        meta = Path(tmp) / "meta"
        meta.mkdir()
        decoded = None
        for mode in pending:
            name = pair + "_" + mode
            run, target = args.runs / name, args.output / name
            row = dict(id=record["id"], name=record["name"], hand=hand, mode=mode)
            source = json.loads(run.with_suffix(".metrics.json").read_text())
            row.update(first_pass_completed=source.get("completed"),
                       first_pass_continuous=source.get("continuous"))
            dataset = None
            try:
                if any(source.get(k) != row[k] for k in ("id", "name", "hand", "mode")):
                    raise ValueError("First-pass metrics disagree with the archived case")
                if (not args.recover and args.source != "local" and
                        not (run / "trajectory_imu.csv").is_file() and
                        (args.source == "terminal" or not (run / "online_poses.csv").is_file()
                         or not batch.rows(run / "online_poses.csv"))):
                    raise ValueError("No metric trajectory in the first pass")
                saved = args.runs / "meta" / pair
                if can_use_metadata(args, run, saved):
                    dataset = saved
                elif decoded is None:
                    # Older frozen batches obtained cam0 times by decoding the
                    # pair. Preserve that selection even for a mono-only study.
                    mono = args.paired_times and "stereo" not in pending
                    prepared = batch.decode(args, record, hand, Path(tmp) / "input",
                                            meta, monocular_only=mono)
                    check_metadata(saved, prepared, monocular_only=mono)
                    if args.evaluate:
                        # Only expose the immutable reference used to score the first
                        # pass. It is opened by metrics.evaluate() after estimation.
                        gt = "state_groundtruth_estimate0"
                        (prepared / gt).symlink_to((saved / gt).resolve(), target_is_directory=True)
                    decoded = prepared
                dataset = dataset or decoded
                row["used_metadata"] = dataset == saved
                row["verified_legacy_inputs"] = args.legacy and dataset != saved
                # A stopped batch must not turn its partially written files
                # into a permanent failure the next time it starts.
                with tempfile.TemporaryDirectory(dir=args.output, prefix=".work_"+name) as work:
                    staged = Path(work) / name
                    log_path = staged.with_suffix(".log")
                    with log_path.open("x") as log:
                        status = subprocess.run(command(args, dataset, run, staged, mode),
                                                stdout=log, stderr=subprocess.STDOUT)
                    if staged.exists():
                        staged.rename(target)
                    log_path.write_text(log_path.read_text().replace(
                        str(staged / "report.json"), str(target / "report.json")))
                    log_path.rename(target.with_suffix(".log"))
                report = target / "report.json"
                if report.exists():
                    result = json.loads(report.read_text())
                    # The temporary image directory is removed at the end of
                    # the hand. Keep a stable path and recipe for replay.
                    result["input"].update(
                        dataset=str(saved) if dataset == saved else None,
                        raw_directory=str(args.cache / "oss" / record["name"]), hand=hand,
                        preparation_inputs=str(args.scripts.parent))
                    batch.save(report, result)
                    row.update(summarize(result))
                    audit = batch.rows(target / "completion.csv")
                    row["added_visual"] = sum(not r["original"] and r["final"] == "viba_visual"
                                             for r in audit)
                if status.returncode:
                    lines = target.with_suffix(".log").read_text().splitlines()
                    raise ValueError("VIBA rejected" if row.get("optimization") == "rejected"
                                     else lines[-1] if lines else f"Exit {status.returncode}")
                row["ok"] = True
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                row.update(ok=False, error=str(exc))
                if dataset is None and (meta / "prepare.log").is_file():
                    target.with_suffix(".prepare.log").write_bytes((meta / "prepare.log").read_bytes())
            batch.save(target.with_suffix(".completion.json"), row)
            print(name, row.get("optimization", "skipped"), row.get("added", "-"),
                  row.get("remaining", "-"), row.get("error", "")[:140], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, help="Input directory of run_worldcode_mocap.py")
    p.add_argument("output", type=Path, help="Separate output tree")
    p.add_argument("--scratch", type=Path, help="Temporary raw image storage")
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--hands", nargs="+", choices=batch.HANDS, default=list(batch.HANDS))
    p.add_argument("--modes", nargs="+", choices=["stereo", "mono"], default=["mono", "stereo"])
    p.add_argument("--cases", nargs="+", help="Restrict to named runs, e.g. 009_lh_mono")
    args = parse_options(p)
    args.runs, args.output = args.runs.resolve(), args.output.resolve()
    if (args.output == args.runs or args.runs in args.output.parents or
            args.output in args.runs.parents):
        p.error("Use a separate output directory outside the first-pass batch")
    config = json.loads((args.runs / "batch.json").read_text())
    args.cache = Path(config["cache"])
    args.scripts = args.runs / "inputs/scripts"
    for key, expected in config["inputs"].items():
        if key.startswith(("scripts/prepare_worldcode", "config/fisheye_masks/", "calib/",
                           "imu_correction.")):
            frozen = args.scripts.parent / key
            if not frozen.is_file() or hashlib.sha256(frozen.read_bytes()).hexdigest() != expected:
                p.error(f"Missing or changed first-pass preparation input: {frozen}")
    args.paired_times = "--paired-timestamps" in (args.scripts / "prepare_worldcode.py").read_text()
    args.imu_correction = (args.scripts.parent / "imu_correction.yaml").is_file()
    index = args.runs / "index.csv"
    try:
        catalog = archive_index(index)
    except (KeyError, OSError, ValueError) as error:
        p.error(str(error))
    ids = args.ids or list(range(1, len(catalog)+1))
    if not all(1 <= i <= len(catalog) for i in ids):
        p.error("Unknown sequence id")
    jobs = batch.select_jobs(catalog, ids, args.hands, args.modes, args.cases)
    base = Path(__file__).resolve().parent
    files = [Path(__file__), Path(batch.__file__), base / "complete_vislam_trajectory.py",
             base / "evaluate_euroc.py",
             *sorted((base / "vislam_completion").glob("*.py"))]
    manifest = dict(runs=str(args.runs), first_pass=config,
                    index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
                    options=command(args, "", "", "")[5:],
                    scripts={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    try:
        legacy = legacy_inputs(args, config, catalog)
    except (OSError, ValueError) as error:
        p.error(str(error))
    args.legacy = bool(legacy)
    if legacy:
        manifest["preparation_inputs"] = {k: digest for k, (_, digest) in legacy.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "completion_batch.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            p.error("Inputs or settings changed. Use another output directory.")
    elif any(args.output.iterdir()):
        p.error("Use an empty output directory")
    batch.save(path, manifest)
    if legacy:
        try:
            stage_legacy_inputs(args, legacy)
        except (OSError, ValueError) as error:
            p.error(str(error))
    for record, hand, modes in jobs:
        process(args, record, hand, modes)
    rows = [json.loads(p.read_text()) for p in sorted(args.output.glob("*.completion.json"))]
    if not rows:
        p.error("No completed first-pass logs matched the selection")
    batch.write_csv(args.output / "completion_metrics.csv", rows)
    ok = sum(r["ok"] for r in rows)
    print(f"Processed {len(rows)} records, {ok} succeeded, {len(rows)-ok} failed.")
    return int(ok != len(rows))


if __name__ == "__main__":
    sys.exit(main())
