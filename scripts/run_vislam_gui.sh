#!/usr/bin/env bash
# Play a stereo/IMU sequence (EuRoC pinhole or raw KB4) with the 10 Hz window.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
if [[ ${1:-} == --help || $# -gt 2 ]]; then
  echo "用法  $0 [EuRoC 或 TUM VI 的 mav0 目录] [输出目录]"
  exit $(( $# > 2 ))
fi
dataset=${1:-"$HOME/data/euroc/MH_01_easy/mav0"}
output=${2:-"$root/results/vislam_gui_$(date +%Y%m%d_%H%M%S)"}
binary="$root/build/extras/tiger_vslam"

if [[ ! -x "$binary" ]]; then
  echo "请先在项目根目录运行 bash scripts/build_all.sh --gui -j3" >&2
  exit 1
fi

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
echo "本次回放输出至 $output"
exec "$binary" --euroc-dir "$dataset" --output "$output" \
  --config "$root/config/vislam-online-calibration.yaml" \
  --image-mode auto --stereo-cycle --ba-window 8 --ba-iterations 4 \
  --loop-features 500 --async-loop-keyframe-stride 8 \
  --async-loop-max-queue-wait-ms 0 --profile-frontend \
  --record-online-odometry --gui --autoplay
