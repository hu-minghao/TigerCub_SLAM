#!/usr/bin/env python3
"""Attach the 512x512 TUM VI rig to an unpacked, calibrated EuRoC export.

Use the official 512_16 export, never the uncalibrated raw bags. The
export already expresses mocap poses in the calibrated IMU body frame.
The adapter links the original data, keeping the source tree untouched.
"""
import argparse
import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path
import shutil
import struct


RIG = Path(__file__).resolve().parents[1] / "data/adapters/tumvi_corridor4/mav0"
TRUTH = "state_groundtruth_estimate0"


def samples(path, columns):
    previous = None
    with path.open() as stream:
        for row in csv.reader(stream):
            if not row or row[0].startswith("#"):
                continue
            t = int(row[0])
            if len(row) != columns or (previous is not None and t <= previous):
                raise ValueError(f"Invalid sample or timestamp order in {path} at {t}")
            previous = t
            yield t, row
    if previous is None:
        raise ValueError(f"No samples in {path}")


def camera_stamps(directory):
    stamps = []
    for t, row in samples(directory / "data.csv", 2):
        name = f"{t}.png"
        path = directory / "data" / name
        if row[1].strip() != name or not path.is_file():
            raise ValueError(f"Missing or misnamed TUM VI image at {path}")
        if not stamps:
            with path.open("rb") as stream:
                header = stream.read(26)
            if (header[:8] != b"\x89PNG\r\n\x1a\n" or len(header) != 26
                    or struct.unpack(">IIBB", header[16:]) != (512, 512, 16, 0)):
                raise ValueError(f"Expected a TUM VI 512_16 grayscale PNG at {path}")
        stamps.append(t)
    return stamps


def coverage(path):
    # The mocap normally samples at 120 Hz. Allow at most two missing
    # samples. Never interpolate an endpoint or form RPE pairs across a gap.
    start = end = None
    intervals = []
    for t, _ in samples(path, 8):
        if end is None:
            start = t
        elif t - end > 25_000_000:
            intervals.append((start, end))
            start = t
        end = t
    intervals.append((start, end))
    return intervals


def exposure_rows(directory, stamps):
    """The DSO export reports milliseconds and a separate photometric response."""
    times = directory / "times.txt"
    response = directory / "pcalib.txt"
    if not times.exists() or not response.exists():
        return []
    curve = [float(x) for x in response.read_text().split()]
    if curve != list(range(256)):
        raise ValueError(f"Nonlinear response in {response}")
    rows = []
    for line in times.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"Expected TUM VI exposure durations in {times}")
        try:
            duration = Decimal(fields[2]) * 1_000_000
            if not duration.is_finite() or duration <= 0 or duration > 1_000_000_000:
                raise ValueError(f"Invalid exposure in {times}")
            rows.append((int(fields[0]), round(duration)))
        except InvalidOperation as error:
            raise ValueError(f"Invalid exposure in {times}") from error
    if [t for t, _ in rows] != stamps or any(d <= 0 for _, d in rows):
        raise ValueError(f"Inconsistent TUM VI exposure times in {times}")
    return rows


def prepare(source, output, monocular=False):
    source = source.resolve(strict=True)
    cameras = ("cam0",) if monocular else ("cam0", "cam1")
    stamps = [camera_stamps(source / name) for name in cameras]
    if stamps[0] != stamps[-1]:
        raise ValueError("TUM VI requires synchronized camera indexes")
    imu = [t for t, _ in samples(source / "imu0/data.csv", 7)]
    if imu[0] > stamps[0][0] or imu[-1] < stamps[0][-1]:
        raise ValueError("IMU stream does not cover all TUM VI images")
    reference = source / "mocap0/data.csv"
    intervals = coverage(reference) if reference.exists() else []
    durations = {name: exposure_rows(source.parent / "dso" / name, stamps[0])
                 for name in cameras if not (source / name / "exposure.csv").is_file()}
    output.mkdir(parents=True, exist_ok=False)
    for name in (*cameras, "imu0"):
        target = output / name
        target.mkdir()
        shutil.copyfile(RIG / name / "sensor.yaml", target / "sensor.yaml")
        (target / "data.csv").symlink_to(source / name / "data.csv")
        if name in cameras:
            (target / "data").symlink_to(source / name / "data", target_is_directory=True)
            if (source / name / "exposure.csv").is_file():
                (target / "exposure.csv").symlink_to(source / name / "exposure.csv")
            elif durations[name]:
                with (target / "exposure.csv").open("w", newline="") as stream:
                    stream.write("# response: linear\n#timestamp [ns],exposure [ns]\n")
                    csv.writer(stream, lineterminator="\n").writerows(durations[name])
    if intervals:
        target = output / TRUTH
        target.mkdir()
        (target / "data.csv").symlink_to(reference)
        (target / "sensor.yaml").write_text(
            "# Calibrated TUM VI export. Mocap poses refer to imu0.\n"
            "T_BS:\n  data: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]\n")
        with (target / "coverage.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["start_ns", "end_ns"])
            writer.writerows(intervals)
    return len(stamps[0]), len(imu), len(intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Unpacked TUM VI 512_16 mav0 directory")
    parser.add_argument("output", type=Path, help="New adapter mav0 directory")
    parser.add_argument("--monocular", action="store_true", help="Use cam0 and imu0 only")
    args = parser.parse_args()
    try:
        frames, packets, intervals = prepare(args.source, args.output, args.monocular)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"{frames} exposures, {packets} IMU packets, {intervals} reference intervals")


if __name__ == "__main__":
    main()
