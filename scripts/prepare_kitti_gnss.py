#!/usr/bin/env python3
"""Make a separate KITTI 00 OXTS GNSS/INS position stream for integration tests.

The odometry reference and these positions share a navigation system.
This is not an independent GNSS accuracy benchmark or raw satellite data.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import tempfile
from zipfile import ZipFile

from prepare_kitti_vio import timestamps

DRIVE = "2011_10_03/2011_10_03_drive_0027_extract"
HEADER = ("timestamp_ns", "latitude_deg", "longitude_deg", "height_m",
          "sigma_e_m", "sigma_n_m", "sigma_u_m", "status")
RECEIVER_HEADER = ("timestamp_ns", "satellite_count", "position_accuracy_m",
                   "navigation_status", "position_mode")


def prepare_fixes(archive, output, rate=5, offset_s=-0.055, *, receiver_only=False):
    if receiver_only:
        if not (output / "data.csv").is_file():
            raise ValueError("Expected an existing GNSS data.csv for --receiver-only")
        if (output / "receiver.csv").exists():
            raise FileExistsError(f"Receiver diagnostics already exist: {output}")
    elif output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    if not 1 <= rate <= 100 or not abs(offset_s) <= 60:
        raise ValueError("Expected 1..100 Hz and a finite offset within 60 seconds")
    metadata = output.parent / "kitti.json"
    if metadata.exists() and json.loads(metadata.read_text())["drive"] != DRIVE:
        raise ValueError("KITTI 00 navigation stream does not match the camera drive")
    prefix = DRIVE + "/oxts/"
    fixes = {}
    with ZipFile(archive) as raw:
        stamps = timestamps(raw, prefix + "timestamps.txt")
        for i, t in enumerate(stamps):
            fields = raw.read(prefix + f"data/{i:010d}.txt").split()
            if len(fields) != 30:
                raise ValueError(f"Expected 30 OXTS fields at {i}")
            lat, lon, h = map(float, fields[:3])
            accuracy = float(fields[23])
            nav, satellites, mode = map(int, fields[25:28])
            if not (abs(lat) <= 90 and abs(lon) <= 180 and math.isfinite(h)
                    and math.isfinite(accuracy)):
                raise ValueError(f"Invalid OXTS fix at {i}")
            valid = nav == 4 and satellites >= 4 and mode > 0 and accuracy > 0
            # OXTS solutions share IMU measurements with VIO. Limit the rate
            # and avoid interpreting the receiver's posacc as exact covariance.
            sigma = max(0.5, accuracy)
            row = (lat, lon, h, sigma, sigma, 2 * sigma, 0 if valid else -1)
            # Keep the original receiver quality separate from the conservative
            # uncertainty used by the solver. Both use the same sampled epoch.
            sample = (row, (satellites, accuracy, nav, mode))
            if fixes.setdefault(int(t), sample) != sample:
                raise ValueError(f"Conflicting OXTS positions at {t}")
    # Use the first original sample of each occupied bin. No resampling or
    # propagation across packet gaps. Preserve invalid solutions for logging.
    rows, receiver = [], []
    start = min(fixes)
    last = -1
    for t, (fix, quality) in sorted(fixes.items()):
        index = (t - start) * rate // 1_000_000_000
        if index != last:
            rows.append((t, *fix))
            receiver.append((t, *quality))
            last = index
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        target = Path(temp) / "gnss0"
        target.mkdir()
        with (target / "data.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows(rows)
        with (target / "receiver.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(RECEIVER_HEADER)
            writer.writerows(receiver)
        if receiver_only:
            if (target / "data.csv").read_bytes() != (output / "data.csv").read_bytes():
                raise ValueError("GNSS data.csv differs. Check the archive and --rate.")
            # Publish without replacing any existing data or map.
            os.link(target / "receiver.csv", output / "receiver.csv")
        else:
            (target / "sensor.yaml").write_text(
                "mode: fix\nsource: kitti_oxts_gnss_ins\n"
                "# OXTS reports the navigation unit position, not the antenna phase centre.\n"
                "body_to_antenna_m: [0, 0, 0]\n"
                "# Image timestamp = OXTS timestamp + offset.\n"
                f"time_offset_s: {offset_s}\n")
            target.rename(output)
    return {"drive": DRIVE, "source": "kitti_oxts_gnss_ins", "epochs": len(rows),
            "invalid": sum(row[-1] < 0 for row in rows), "rate_hz": rate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="KITTI 00 extract ZIP or compact oxts.zip")
    parser.add_argument("output", type=Path, help="MAV0/gnss0 directory")
    parser.add_argument("--receiver-only", action="store_true",
                        help="Add receiver.csv to matching existing fixes, without changing them")
    parser.add_argument("--rate", type=int, default=5, help="Position update rate in Hz")
    parser.add_argument("--offset-s", type=float, default=-0.055)
    args = parser.parse_args()
    print(json.dumps(prepare_fixes(args.archive, args.output, args.rate, args.offset_s,
                                   receiver_only=args.receiver_only), indent=2))
