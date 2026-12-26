#!/usr/bin/env python3
"""Measure VINS-Mono startup on the frozen inputs of a WorldCode batch.

Only the offline transport is replaced. VINS-Mono's original tracker and
estimator run in a separate process and receive camera/IMU measurements.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace

import numpy as np

import run_worldcode_mocap as wc

# (camera rate Hz, gyro rectification, VINS publish limit Hz)
# Zero selects every exposure. The original tracker's count and distance
# parameters are fixed for all runs.
MODES = {"shared": (20, True, 0), "shared10": (20, True, 10),
         "native": (0, False, 10), "native20": (20, False, 0)}
SENSORS = ("cam0/data.csv", "cam0/sensor.yaml", "imu0/data.csv", "imu0/sensor.yaml")


def summarize(directory, case):
    stamps = [int(s) for s in (directory / "selected.txt").read_text().split()]
    if not stamps or any(a >= b for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Empty or unordered exposure list")
    events = wc.rows(directory / "events.csv")
    starts = []
    previous, active, restarts = -1, False, 0
    stable = None
    for row in events:
        i = int(row["frame"])
        if not previous < i < len(stamps) or stamps[i] != int(row["stamp_ns"]):
            raise ValueError("Event does not match the selected exposure")
        elapsed = (stamps[i] - stamps[0]) * 1e-9
        if not math.isclose(float(row["elapsed_s"]), elapsed, abs_tol=1e-7):
            raise ValueError("Wrong event time origin")
        running = row["active"] == "1"
        if running and not active:
            starts.append(dict(first_s=elapsed, frame=i, attempts=int(row["attempts"]),
                               features=int(row["features"]),
                               first_wall_s=float(row["io_and_process_ms"]) / 1000,
                               last_process_ms=float(row["process_ms"])))
        elif active and not running:
            restarts += 1
        if (row["active"] not in ("0", "1") or int(row["starts"]) != len(starts)
                or int(row["restarts"]) != restarts):
            raise ValueError("Inconsistent VINS state transitions")
        if running and stable is None and stamps[i] - stamps[starts[-1]["frame"]] >= 2_000_000_000:
            stable = starts[-1]["first_s"]
        previous, active = i, running
    return dict(case=case, selected=len(stamps), stamp0=stamps[0], frames=len(events),
                duration=(stamps[-1] - stamps[0]) * 1e-9,
                stop_s=(stamps[previous] - stamps[0]) * 1e-9 if events else 0,
                attempts_total=int(events[-1]["attempts"]) if events else 0,
                restarts=restarts, starts=starts, stable_s=stable, success=bool(starts),
                **(starts[0] if starts else {}))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sensors(batch, case, mav0):
    ref = batch / "meta" / case
    if (ref / "ready.json").is_file():
        for name in SENSORS:
            if (ref / name).read_bytes() != (mav0 / name).read_bytes():
                raise ValueError(f"{case} input differs from batch: {name}")
        if (ref / "mask0.png").is_file() and (
                not (mav0 / "mask0.png").is_file() or
                (ref / "mask0.png").read_bytes() != (mav0 / "mask0.png").read_bytes()):
            raise ValueError(f"{case} input differs from batch: mask0.png")


def run_case(batch, directory, case, mode, mav0, binaries, td, hold):
    rate, warp, freq = MODES[mode]
    with tempfile.TemporaryDirectory(prefix=case + "_", dir=directory) as work:
        d = Path(work)
        selected = d / "selected.txt"
        reader, estimator = binaries
        camera = [reader, mav0, str(td), str(rate), str(int(warp)), selected]
        engine = [estimator, mav0 / "imu0/data.csv", d / "events.csv",
                  str(freq), "120", "30", str(hold)]
        start = time.monotonic()
        with (d / "run.log").open("w") as log:
            print(*camera, file=log, flush=True)
            print(*engine, file=log, flush=True)
            with subprocess.Popen(camera, stdout=subprocess.PIPE, stderr=log) as source:
                try:
                    code = subprocess.run(engine, stdin=source.stdout, stdout=log,
                                          stderr=subprocess.STDOUT, timeout=900).returncode
                finally:
                    source.stdout.close()
                    try:
                        status = source.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        source.kill()
                        raise
        if status or code:
            tail = (d / "run.log").read_text(errors="replace")[-1200:]
            raise RuntimeError(f"{case} reader {status}, estimator {code}\n{tail}")
        result = summarize(d, case)
        result["run_wall_s"] = time.monotonic() - start
        reference = batch / (case + "_mono") / "image_selection.csv"
        if rate == 20 and reference.with_name("run.json").exists():
            if ([int(row["timestamp_ns"]) for row in wc.rows(reference)]
                    != [int(s) for s in selected.read_text().split()]):
                raise ValueError(f"{case} camera selection differs from Tiger")
        wc.save(d / "metrics.json", result)
        d.rename(directory / case)
    print(mode, case, result.get("first_s"), result["stable_s"], flush=True)


def aggregate(records):
    times = [r["first_s"] for r in records if r["success"]]
    return dict(total=len(records), started=len(times), within_3s=sum(t <= 3 for t in times),
                held_2s=sum(r["stable_s"] is not None for r in records),
                p50_s=np.median(times) if times else None,
                p90_s=np.percentile(times, 90) if times else None)


def report(directory, catalog):
    records = []
    for case, record in catalog.items():
        path = directory / case / "metrics.json"
        if path.exists():
            data = json.loads(path.read_text())
            data.pop("starts")
            records.append(dict(day=record["name"].split("_")[2][:10], hand=case[-2:], **data))
    wc.write_csv(directory / "startup.csv", records)
    groups = []
    for day in ["all"] + sorted({r["day"] for r in records}):
        for hand in ("all", "lh", "rh"):
            subset = [r for r in records if day in ("all", r["day"]) and hand in ("all", r["hand"])]
            if subset:
                groups.append(dict(day=day, hand=hand, **aggregate(subset)))
    wc.write_csv(directory / "summary.csv", groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="output of run_worldcode_mocap.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--build-dir", type=Path, default=wc.ROOT / "build")
    parser.add_argument("--cases", nargs="+", help="e.g. 009_lh 009_rh")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["shared"])
    parser.add_argument("--hold", type=float, default=2., help="seconds after startup, -1 to replay all")
    parser.add_argument("--scratch", type=Path, help="temporary directory for decoding")
    parser.add_argument("--mav0", type=Path, help="reuse a matching decoded sequence for one case")
    args = parser.parse_args()
    if not math.isfinite(args.hold) or (args.hold != -1 and args.hold < 0):
        parser.error("--hold must be non-negative or -1")
    batch = args.batch.resolve()
    header = json.loads((batch / "batch.json").read_text())
    catalog = {f"{int(row['id']):03d}_{hand}": row
               for row in wc.rows(batch / "index.csv") for hand in wc.HANDS}
    cases = list(dict.fromkeys(args.cases or catalog))
    if not cases or set(cases) - set(catalog):
        parser.error("Select cases from the batch index, e.g. --cases 009_lh 009_rh")
    if args.mav0 and (len(cases) != 1 or not (batch / "meta" / cases[0] / "ready.json").is_file()):
        parser.error("--mav0 requires one case with archived sensor metadata")
    bindir = args.build_dir.resolve() / "scripts/vins_mono_init"
    binaries = [bindir / ("vins_init_" + name) for name in ("reader", "estimator")]
    if not all(p.is_file() for p in binaries):
        parser.error(f"Build target vins_mono_init first (expected executables in {bindir})")
    for name, expected in header["inputs"].items():
        if name != "tiger_vslam" and digest(batch / "inputs" / name) != expected:
            raise ValueError(f"Changed batch input: {name}")
    settings = dict(batch=digest(batch / "batch.json"), index=digest(batch / "index.csv"),
                    binaries={p.name: digest(p) for p in binaries}, hold=args.hold)
    directories = {}
    for mode in dict.fromkeys(args.modes):
        directory = args.output / mode
        directories[mode] = directory
        directory.mkdir(exist_ok=True, parents=True)
        current = directory / "settings.json"
        policy = dict(settings, mode=mode, policy=list(MODES[mode]))
        if current.exists():
            if json.loads(current.read_text()) != policy:
                raise ValueError(f"Different settings in {directory}, choose a new output")
        elif any(directory.iterdir()):
            raise ValueError(f"Nonempty output with missing settings: {directory}")
        else:
            wc.save(current, policy)
    prep = SimpleNamespace(cache=Path(header["cache"]), scripts=batch / "inputs/scripts",
                           imu_correction="imu_correction.yaml" in header["inputs"])
    for case in cases:
        missing = [m for m, p in directories.items() if not (p / case / "metrics.json").exists()]
        if not missing:
            continue
        hand = case[-2:]
        td = header["left_ms" if hand == "lh" else "right_ms"] * .001
        with tempfile.TemporaryDirectory(prefix=case + "_", dir=args.scratch) as work:
            tmp = Path(work)
            mav0 = args.mav0 or wc.decode(prep, catalog[case], hand, tmp / "input", tmp,
                                         monocular_only=True)
            verify_sensors(batch, case, mav0)
            for mode in missing:
                run_case(batch, directories[mode], case, mode, mav0, binaries, td, args.hold)
    for directory in directories.values():
        report(directory, catalog)


if __name__ == "__main__":
    main()
