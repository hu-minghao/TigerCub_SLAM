#!/usr/bin/env bash
# Build only the headless EuRoC or TUM VI example. Reuse the external estimator library.
set -euo pipefail

usage() {
  echo "Usage  $0 [--v1-ros] [--tum-vi | --native-resolution] [--monocular] [--pitch FILE] [--repeat N] ORB_ROOT MAV0_DIR OUTPUT"
  echo "Default uses cv::Mat examples with OPENCV_PREFIX and PANGOLIN_PREFIX."
  echo "--v1-ros uses the orb_slam3_ros package root, system OpenCV 4 and Pangolin."
}
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
mode=(--stereo)
options=()
count=1
v1=false
tum_vi=false
while [[ ${1:-} == --* ]]; do
  case $1 in
    --monocular) mode=() ;;
    --tum-vi) tum_vi=true; options+=("$1") ;;
    --v1-ros) v1=true; options+=("$1") ;;
    --pitch) options+=(--pitch "${2:?missing stereo_pitch.json}"); shift ;;
    --original-extrinsic|--include-startup|--native-resolution) options+=("$1") ;;
    --repeat) count=${2:?missing count}; shift ;;
    --help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done
if [[ $# != 3 || ! $count =~ ^[1-9][0-9]*$ ]]; then usage >&2; exit 2; fi
package=$(realpath "$1")
dataset=$(realpath "$2")
if $v1; then
  orb="$package/orb_slam3"
  core=orb_slam3_ros
  vocab="$orb/Vocabulary/ORBvoc.txt.bin"
  read -r -a opencv_flags <<< "$(pkg-config --cflags opencv4)"
  # Only the recorder reads System::mpAtlas for the IMU initialization flag.
  # Leave the external estimator, headers and shared library untouched.
  headers=(-fno-access-control -DHAVE_GLEW -DHAVE_EIGEN -march=native
           -isystem "$orb/Thirdparty" "${opencv_flags[@]}")
  search=()
  libs=(-lpango_display -lpango_opengl -lGLEW)
  extra=
else
  orb=$package
  core=ORB_SLAM3
  vocab="$orb/Vocabulary/ORBvoc.txt"
  cv=$(realpath "${OPENCV_PREFIX:?Set OPENCV_PREFIX}")
  pan=$(realpath "${PANGOLIN_PREFIX:?Set PANGOLIN_PREFIX}")
  headers=(-isystem "$cv/include" -isystem "$pan/include")
  search=(-L"$cv/lib" -L"$pan/lib")
  libs=(-lpangolin)
  extra=":$cv/lib:$pan/lib"
fi
if [[ ! -f "$orb/lib/lib$core.so" || ! -f "$vocab" ||
      ${dataset##*/} != mav0 || ! -s "$dataset/imu0/data.csv" ]]; then
  echo "Expected an ORB-SLAM3 library, vocabulary and EuRoC mav0 directory" >&2
  exit 1
fi
# Refuse to mix repeat sets, including compilations from different checkouts.
mkdir -p -- "$(dirname -- "$3")"
mkdir -- "$3"
out=$(realpath "$3")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 "$root/scripts/prepare_orbslam3_euroc.py" "$package" "$out" --dataset "$dataset" \
  --opencv-threads 1 "${mode[@]}" "${options[@]}"

export LD_LIBRARY_PATH="$orb/lib$extra:$orb/Thirdparty/g2o/lib:$orb/Thirdparty/DBoW2/lib"
"${CXX:-g++}" -std=c++14 -DCOMPILEDWITHC11 -O1 -D_GLIBCXX_ASSERTIONS \
  -isystem "$orb/include" -isystem "$orb/include/CameraModels" -isystem "$orb" \
  -isystem "$orb/Thirdparty/Sophus" -isystem "${EIGEN_INCLUDE_DIR:-/usr/include/eigen3}" \
  "${headers[@]}" "$out/record.cc" -o "$out/record" \
  -L"$orb/lib" "${search[@]}" -l"$core" -lopencv_core -lopencv_imgcodecs \
  -lopencv_imgproc -lopencv_calib3d "${libs[@]}" -lGL -pthread
inputs=("${dataset%/mav0}" "$out/timestamps.txt")
if $tum_vi; then
  inputs=("$dataset/cam0/data")
  if [[ ${#mode[@]} -gt 0 ]]; then inputs+=("$dataset/cam1/data"); fi
  inputs+=("$out/timestamps.txt" "$dataset/imu0/data.csv")
fi
for ((i=1; i<=count; ++i)); do
  mkdir "$out/run-$i"
  (
    cd "$out/run-$i"
    echo "ORB-SLAM3 $i / $count"
    { time -p "$out/record" "$vocab" "$out/settings.yaml" \
      "${inputs[@]}" live >orb.log 2>&1; } 2>timing.txt
    test -s orb-tcw.txt && test -s f_live.txt || { tail -n 10 orb.log >&2; exit 1; }
    if $v1; then
      [[ "$(wc -l < orb-twb.txt)" == "$(wc -l < orb-tcw.txt)" ]] ||
        { echo "Incomplete ORB body exports in run $i" >&2; exit 1; }
    fi
    [[ "$(wc -l < orb-exposures.txt)" == "$(wc -l < "$out/timestamps.txt")" ]] ||
      { echo "Incomplete sequence in run $i" >&2; exit 1; }
    wc -l orb-tcw.txt f_live.txt orb-exposures.txt
  )
done
