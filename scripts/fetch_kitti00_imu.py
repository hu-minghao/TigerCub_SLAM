#!/usr/bin/env python3
"""Fetch just the KITTI 00 Raw OXTS stream, left timestamps and calibration.

The KITTI 2011_10_03_drive_0027 extract is 26.84 GB. Its OXTS files and
left image clock live in the first 26.54 MB. The pinned directory allows
ZipFile to check each member's CRC without retrieving any image or scan.
"""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED


BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/"
DRIVE = "2011_10_03_drive_0027"
RAW = f"{BASE}{DRIVE}/{DRIVE}_extract.zip"
# Inclusive ranges and SHA-256 of the original ZIP members area and ZIP64
# directory respectively. Abort if the archive is replaced or repacked.
RANGES = (
    (0, 26539319, "e21dc56bd9b763e3a4fb174cbd0a278b8cb35096f11cbd12416af7c3e84b7d9b"),
    (26831397802, 26840921148, "7697158be3828f9ddcca4473b85148f3d4ed5c2dcb5d348f840a12a35698db15"),
)


def fetch(url, start, end, expected):
    headers = {"Range": f"bytes={start}-{end}"} if url == RAW else {}
    with urlopen(Request(url, headers=headers), timeout=120) as response:
        if headers and response.status != 206:
            raise ValueError("Server ignored Range, refusing to download the full archive")
        data = response.read(end - start + 2)
    if len(data) != end - start + 1 or sha256(data).hexdigest() != expected:
        raise ValueError(f"KITTI checksum mismatch at {start}-{end} in {url}")
    return data


def subset(output, ranges=RANGES):
    # Temporary sparse file on Linux. Only two verified ranges occupy disk.
    with TemporaryFile(dir=output.parent) as sparse:
        for start, end, digest in ranges:
            sparse.seek(start)
            sparse.write(fetch(RAW, start, end, digest))
        with ZipFile(sparse) as raw, ZipFile(output, "x", ZIP_DEFLATED) as out:
            for name in raw.namelist():
                if name.endswith(("/oxts/timestamps.txt", "/image_00/timestamps.txt")) or (
                        "/oxts/data/" in name and name.endswith(".txt")):
                    out.writestr(name, raw.read(name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for oxts.zip and calib.zip")
    output = parser.parse_args().output
    if output.exists() or output.is_symlink():
        parser.error(f"Use a new directory or reuse the existing archives in {output}")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            target = Path(tmp) / "kitti00-raw"
            target.mkdir()
            (target / "calib.zip").write_bytes(fetch(
                BASE + "2011_10_03_calib.zip", 0, 4074,
                "67f1f4dcfff4370f8ad1ccaf4fb013fca3f02abd650115f318ce9b1d0991a58c"))
            subset(target / "oxts.zip")
            target.rename(output)
    except (ValueError, OSError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Saved KITTI 00 OXTS and calibration in {output}")


if __name__ == "__main__":
    main()
