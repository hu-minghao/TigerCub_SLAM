#!/usr/bin/env python3
"""Prepare a headless, timestamp-paced copy of the ORB-SLAM3 EuRoC or TUM VI example.

Supports the cv::Mat examples (ef97841) and the Sophus examples bundled
with orb_slam3_ros (cfeb5ab). Only the result directory receives changes.
"""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from run_orb_baseline import rotation_matrix


def image_stamps(dataset, stereo):
    """Use the exact image file stems expected by the EuRoC examples."""
    def index(name):
        stamps = []
        with (dataset / name / "data.csv").open() as stream:
            for row in csv.reader(stream):
                if not row or row[0].startswith("#"):
                    continue
                stamp = int(row[0])
                if (len(row) != 2 or row[1].strip() != f"{stamp}.png" or
                        (stamps and stamps[-1] >= stamp)):
                    raise ValueError(f"Invalid EuRoC image index in {name}")
                stamps.append(stamp)
        return stamps

    stamps = index("cam0")
    if stereo:
        right = set(index("cam1"))
        stamps = [t for t in stamps if t in right]
    if not stamps:
        raise ValueError("No usable image timestamps")
    return stamps


def replace_matrix(text, key, value):
    if not np.all(np.isfinite(value)):
        raise ValueError(f"Invalid {key}")
    data = ", ".join(str(float(x)) for x in value.ravel())
    pattern = r"(^" + re.escape(key) + r":\s*!!opencv-matrix.*?data:\s*)\[[^]]+\]"
    result, count = re.subn(pattern, lambda m: m[1] + "[" + data + "]", text,
                            flags=re.MULTILINE | re.DOTALL)
    if count != 1:
        raise ValueError(f"Expected one {key} matrix")
    return result


def rectified_settings(text, fit=None):
    # The old stereo example rectifies both images before TrackStereo.
    # Compose T_BC with the inverse of R_rectified,physical.
    import cv2
    # Respect OpenCV matrix precision tags, including single-precision Tbc.
    source = cv2.FileStorage(text, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    try:
        bc, left, right = [source.getNode(k).mat() for k in ("Tbc", "LEFT.R", "RIGHT.R")]
    finally:
        source.release()
    if bc is None or left is None or right is None:
        raise ValueError("Missing stereo calibration")
    bc = bc.astype(float)
    bc[:3, :3] = bc[:3, :3] @ left.T
    text = replace_matrix(text, "Tbc", bc)
    if fit and fit["accepted"]:
        pitch = float(fit["pitch_rad"])
        if not abs(pitch) < .02:
            raise ValueError("Unsafe stereo pitch")
        rx = rotation_matrix(Rotation.from_rotvec([pitch, 0., 0.]))
        text = replace_matrix(text, "RIGHT.R", rx @ right)
    return text


def native_resolution(text):
    """Retain the calibrated size instead of the V1 example's optional resize."""
    return re.sub(r"^Camera\.new(?:Height|Width):[^\n]*\n?", "", text, flags=re.MULTILINE)


def stereo_rig_settings(text, fit):
    # V1 derives both rectification maps and T_BC internally. Apply the
    # optional first-pair correction to the physical right camera only.
    if not fit or not fit["accepted"]:
        return text
    import cv2
    source = cv2.FileStorage(text, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    try:
        relative = source.getNode("Stereo.T_c1_c2").mat()
    finally:
        source.release()
    if relative is None or relative.shape != (4, 4):
        raise ValueError("Missing physical stereo transform")
    relative = relative.astype(float)
    baseline = relative[:3, 3]
    pitch = float(fit["pitch_rad"])
    if not abs(pitch) < .02 or not np.linalg.norm(baseline) > 1.e-6:
        raise ValueError("Unsafe stereo calibration")
    rot = Rotation.from_rotvec(pitch * baseline / np.linalg.norm(baseline))
    relative[:3, :3] = rotation_matrix(rot) @ relative[:3, :3]
    return replace_matrix(text, "Stereo.T_c1_c2", relative)


def instrument(source, stereo, include_startup=False, threads=None, v1_ros=False,
               tum_vi=False):
    ctor = "IMU_STEREO" if stereo else "IMU_MONOCULAR"
    viewer = ctor + (", false" if v1_ros and stereo and not tum_vi else ", true")
    images = "imLeft,imRight" if v1_ros else "imLeftRect,imRightRect"
    call = (f"SLAM.TrackStereo({images},tframe,vImuMeas);" if stereo else
            "SLAM.TrackMonocular(im,tframe,vImuMeas);")
    imu_loop = "while(vTimestampsImu[seq][first_imu[seq]]<="
    rewind = "first_imu[seq]--;"
    if (any(source.count(key) != 1 for key in ("int main(", viewer, call, rewind))
            or source.count(imu_loop) != 2):
        raise ValueError("Expected an unmodified ORB-SLAM3 example for this dataset")
    # MH_04 cam0 starts 25 ms before imu0. The example assumes that the
    # first sample precedes the first image and otherwise decrements 0 to
    # -1. Keep all images, and pass only existing IMU packets to Track*.
    source = source.replace(rewind, "if (first_imu[seq] > 0) " + rewind)
    source = source.replace(imu_loop, "while(first_imu[seq] < nImu[seq] && "
                            "vTimestampsImu[seq][first_imu[seq]]<=")
    source = source.replace("int main(", "#include <iomanip>\nint main(")
    head = source.index("{", source.index("int main(")) + 1
    setup = '\n    std::ofstream track("orb-tcw.txt");\n    if (!track) return 2;\n'
    setup += '    std::ofstream processed("orb-exposures.txt");\n    if (!processed) return 2;\n'
    if v1_ros:
        setup += '    std::ofstream body("orb-twb.txt");\n    if (!body) return 2;\n'
    if threads is not None:
        if threads < 1:
            raise ValueError("Expected positive OpenCV thread count")
        setup += f"    cv::setNumThreads({threads});\n"
    source = source[:head] + setup + source[head:]
    source = source.replace(viewer, ctor + ", false")
    valid = "SLAM.GetTrackingState() == 2"
    if not v1_ros:
        valid = "!tcw.empty() && " + valid
    if not include_startup:
        # The ROS fork calls LocalMapping::GetCurrKFTime before it checks
        # isImuInitialized(). At the first stereo frame its current keyframe
        # can still be unset. Read the synchronized Atlas flag directly.
        valid += (" && SLAM.mpAtlas->isImuInitialized()" if v1_ros else
                  " && SLAM.GetTimeFromIMUInit() > 0.")
    # GetImuTwb() reads the current frame in this ROS fork. Retain the
    # returned camera pose too so the scorer can check the rigid transform.
    body_pose = """
                const auto camera = tcw.matrix();
                const auto twb = SLAM.GetImuTwb();
                const auto q = twb.unit_quaternion();
                const auto p = twb.translation();
                body << std::setprecision(18) << tframe << " "
                     << p.x() << " " << p.y() << " " << p.z() << " "
                     << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\\n";""" if v1_ros else ""
    camera_type = "auto" if v1_ros else "cv::Mat"
    element = "camera(r,c)" if v1_ros else "tcw.at<float>(r,c)"
    # Keep pacing and the native SaveTrajectoryEuRoC calls in the example.
    return source.replace(call, f"""const {camera_type} tcw = {call}
            processed << std::setprecision(18) << tframe << "\\n";
            if ({valid}) {{{body_pose}
                track << std::setprecision(18) << tframe;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 4; ++c) track << " " << {element};
                track << std::endl;
            }}""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orb_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stereo", action="store_true")
    parser.add_argument("--v1-ros", action="store_true",
                        help="Use the orb_slam3_ros v1.0 package root and Sophus examples")
    parser.add_argument("--tum-vi", action="store_true",
                        help="Use the V1 raw TUM-VI example and factory KB4 calibration")
    parser.add_argument("--native-resolution", action="store_true",
                        help="Omit optional V1 Camera.newWidth and Camera.newHeight settings")
    parser.add_argument("--original-extrinsic", action="store_true")
    parser.add_argument("--pitch", type=Path, help="Tiger first-pair stereo_pitch.json")
    parser.add_argument("--include-startup", action="store_true",
                        help="Log all tracked poses including pre-metric startup")
    parser.add_argument("--opencv-threads", type=int)
    parser.add_argument("--dataset", type=Path, help="Read cam0[/cam1] indexes in this mav0 "
                        "directory to write timestamps.txt")
    args = parser.parse_args()
    if args.tum_vi and (not args.v1_ros or args.pitch or args.native_resolution):
        parser.error("--tum-vi requires --v1-ros and the unmodified TUM-VI calibration")
    if args.native_resolution and not args.v1_ros:
        parser.error("--native-resolution requires --v1-ros")
    if args.pitch and (not args.stereo or args.original_extrinsic):
        parser.error("--pitch requires the rectified stereo configuration")
    mode = "Stereo-Inertial" if args.stereo else "Monocular-Inertial"
    if args.v1_ros:
        if args.original_extrinsic:
            parser.error("V1 already composes the rectification rotation internally")
        example = args.orb_root / "orb_slam3/Examples"
        settings = args.orb_root / "config" / mode
    else:
        settings = example = args.orb_root / "Examples" / mode
    camera = "stereo" if args.stereo else "mono"
    sequence = "tum_vi" if args.tum_vi else "euroc"
    src = example / f"{camera}_inertial_{sequence}.cc"
    code = instrument(src.read_text(), args.stereo, args.include_startup, args.opencv_threads,
                      args.v1_ros, args.tum_vi)
    config = (settings / ("TUM-VI.yaml" if args.tum_vi else "EuRoC.yaml")).read_text()
    if args.native_resolution:
        config = native_resolution(config)
    if args.stereo and not args.original_extrinsic and not args.tum_vi:
        fit = json.loads(args.pitch.read_text()) if args.pitch else None
        config = (stereo_rig_settings if args.v1_ros else rectified_settings)(config, fit)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() in (example.resolve(), settings.resolve()):
        parser.error("Use a separate results directory")
    if args.dataset:
        stamps = image_stamps(args.dataset, args.stereo)
        (args.output / "timestamps.txt").write_text("".join(f"{t}\n" for t in stamps))
    (args.output / "record.cc").write_text(code)
    (args.output / "settings.yaml").write_text(config)


if __name__ == "__main__":
    main()
