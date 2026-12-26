#!/usr/bin/env bash
# Reproduce the VISLAM accuracy profiles on an entire sequence.
set -euo pipefail

usage() {
  echo "用法  $0 [--monocular|--stereo] [--gui] [--online-only] [选项] MAV0_DIR OUTPUT_DIR"
  echo "默认运行双目 VI，记录在线机体位姿和 IMU 包，结束后进行多视图联合优化。"
  echo "按 sensor.yaml 自动选择针孔或原始鱼眼模型。单目仅读取 cam0 和 imu0。"
  echo "--kitti00-vio  KITTI 00 在线 VIO。默认单目，加 --stereo 使用双目。关闭历史图、回环与终局优化。"
  echo "--gvins  单目或双目 VIO 加 GNSS，自动识别 gnss0/sensor.yaml 中的 fix 或 raw。"
  echo "--gnss off|fix|raw  手动选择 GNSS 全局定位，默认关闭。--gnss-dir DIR 指定输入目录，默认 MAV0_DIR/gnss0。"
  echo "--estimate-gnss-extrinsic / --fixed-gnss-extrinsic  在线估计或固定 IMU 至天线的三维杆臂，覆盖 GNSS 配置。"
  echo "--gnss-joint  筛选后的 GNSS 观测进入主 VI 滑窗，更新导航状态、地图点和边缘化先验。省略时仅全局图使用 GNSS。"
  echo "--calibrate-camera-imu  在 VI 滑窗中按可观测性估计相机与 IMU 的旋转、平移和时差。加 --fixed-imu-offset 固定时差。"
  echo "--gnss-map auto|osm|offline|FILE  GNSS 三维底图。默认优先本地 map.geojson，缺图时在线加载当前区域。"
  echo "--loop-model auto|4dof|se3|off  选择在线回环模型。--compare-loop-models 同时记录另一模型。"
  echo "--history-mode async|sync  指定历史图执行方式。默认按 IMU 时钟播放并异步更新。"
  echo "--offline-imu  无界面加速回放，历史图默认同步，适合复现计算结果。"
  echo "--no-realtime-priority  使用程序的非实时特征数和跟踪预算，适合离线排查弱跟踪。"
  echo "--worldcode  使用 config/vislam-worldcode-fisheye*.yaml（TARS worldcode 鱼眼）。"
  echo "--rolling-shutter / --no-rolling-shutter  开关逐行校正，WorldCode 单双目默认开启。"
  echo "--rs-row-delay-us US / --rs-time-offset-ms MS  覆盖当前图像分辨率的行延时和中心行时间偏移。"
  echo "--track-ray-check / --no-track-ray-check  开关轨迹射线过滤，默认跟随逐行校正。"
  echo "--track-ray-imu / --no-track-ray-imu  选择陀螺或视觉旋转。"
  echo "--image-rate-hz HZ  按原始时间戳限制图像输入频率，0 表示保留全部图像。"
  echo "--track-outliers / --no-track-outliers  在位姿求解前筛除射线异常和随相机运动的特征。"
  echo "--track-ray-threshold-deg DEG / --track-ray-window-s SEC  设置角度门限和历史时长。"
  echo "--imu-offset-s SEC  单独覆盖 VI 的相机到 IMU 时间偏移。"
  echo "--imu-solver multiview|sparse|staged|auto|jacobi|cluster  默认 multiview 选帧优化，sparse 直接全帧优化，staged 先选帧再全帧。"
  echo "--global-iterations N  设置每次终局求解的迭代上限，默认 10。"
  echo "--exit-on-finish  完成时自动退出 --gui 窗口。"
  echo "--check-config 只校验启动参数和后端配置，不打开窗口、不回放或写入输出目录。"
  echo "--repeat N 串行运行并将结果、日志和计时分别保存到新目录下的 run-1 到 run-N。"
  echo "可用 TIGER_VSLAM_BIN 指定已编译的 tiger_vslam 路径。"
}
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
camera=
kitti=false
gui=false
smooth=true
check_config=false
repeat=
loop=auto
history=
compare=false
offline=false
exit_on_finish=false
sensor_args=()
worldcode=false
realtime=true
overrides=()
solver=
iterations=
while [[ ${1:-} == --* ]]; do
  case $1 in
    --monocular|--stereo)
      selected=stereo
      if [[ $1 == --monocular ]]; then selected=mono; fi
      if [[ -n $camera && $camera != "$selected" ]]; then
        echo "--monocular 与 --stereo 只能选择一种。" >&2
        exit 2
      fi
      camera=$selected ;;
    --kitti00-vio) kitti=true; smooth=false ;;
    --gvins|--gnss-joint|--estimate-gnss-extrinsic|--fixed-gnss-extrinsic|--calibrate-camera-imu|--fixed-imu-offset)
      sensor_args+=("$1") ;;
    --gnss)
      case ${2:-} in
        off|fix|raw) sensor_args+=(--gnss "$2"); shift ;;
        *) usage >&2; exit 2 ;;
      esac ;;
    --gnss-dir|--gnss-map)
      if [[ -z ${2:-} || $2 == --* ]]; then usage >&2; exit 2; fi
      sensor_args+=("$1" "$2"); shift ;;
    --gui) gui=true ;;
    --online-only) smooth=false ;;
    --offline-imu) offline=true ;;
    --exit-on-finish) exit_on_finish=true ;;
    --compare-loop-models) compare=true ;;
    --worldcode) worldcode=true ;;
    --no-realtime-priority) realtime=false ;;
    --rolling-shutter|--no-rolling-shutter|--track-ray-check|--no-track-ray-check|--track-ray-imu|--no-track-ray-imu|--track-outliers|--no-track-outliers)
      overrides+=("$1") ;;
    --rs-row-delay-us|--rs-time-offset-ms|--track-ray-threshold-deg|--track-ray-window-s|--imu-offset-s|--image-rate-hz)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      overrides+=("$1" "$2"); shift ;;
    --imu-solver)
      case ${2:-} in
        multiview|sparse|staged|auto|jacobi|cluster) solver=$2; shift ;;
        *) usage >&2; exit 2 ;;
      esac ;;
    --global-iterations)
      if [[ ! ${2:-} =~ ^[1-9][0-9]*$ ]]; then usage >&2; exit 2; fi
      iterations=$2; shift ;;
    --loop-model)
      case ${2:-} in
        auto|off|se3|4dof) loop=$2; shift ;;
        *) usage >&2; exit 2 ;;
      esac ;;
    --history-mode)
      case ${2:-} in
        async|sync) history=$2; shift ;;
        *) usage >&2; exit 2 ;;
      esac ;;
    --check-config) check_config=true ;;
    --repeat)
      if [[ ! ${2:-} =~ ^[1-9][0-9]*$ ]]; then usage >&2; exit 2; fi
      repeat=$2; shift ;;
    --help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done
if [[ $# != 2 ]]; then usage >&2; exit 2; fi
if $kitti && $worldcode; then
  echo "--kitti00-vio 和 --worldcode 对应不同传感器配置，不能同时启用。" >&2
  exit 2
fi
if $kitti; then
  camera=${camera:-mono}
  if [[ $camera == stereo && ( ! -f $1/cam1/data.csv || ! -f $1/cam1/sensor.yaml ) ]]; then
    echo "双目 KITTI VIO 缺少 cam1，请先用 scripts/prepare_kitti_vio.py --add-right 补充右目。" >&2
    exit 2
  fi
  if [[ $loop != auto && $loop != off ]] || $compare; then
    echo "--kitti00-vio 仅支持关闭回环的在线 VIO。" >&2
    exit 2
  fi
  loop=off
  if [[ $history == async ]]; then
    echo "--kitti00-vio 不启用历史图，请去掉 --history-mode async。" >&2
    exit 2
  fi
  history=sync
  if ! $check_config && [[ ! -f $1/imu0/data.csv || ! -f $1/imu0/sensor.yaml ]]; then
    echo "缺少 OXTS 测量或标定。请用 scripts/prepare_kitti_vio.py 准备 KITTI 00 VIO 数据。" >&2
    exit 2
  fi
fi
camera=${camera:-stereo}
if $check_config && [[ -n $repeat ]]; then usage >&2; exit 2; fi
if ($offline && $gui) || ($exit_on_finish && ! $gui) ||
   ($compare && [[ $loop == off ]]); then usage >&2; exit 2; fi
if ! $smooth && [[ -n $solver || -n $iterations ]]; then usage >&2; exit 2; fi
if $offline; then history=${history:-sync}; fi
history=${history:-async}

mode=(--stereo-cycle)
features=250
worldcode_live=false
if $worldcode && $realtime && ! $offline && [[ $history == async ]]; then
  worldcode_live=true
  features=235
  mode+=(--tracking-pose-iterations 5 --tracking-refine-iterations 3)
fi
if [[ $camera == mono ]]; then
  mode[0]=--monocular
  features=320
  # The live mono tracker uses CPU Mats. Avoid probing GPU drivers on
  # the first ORB recovery, while respecting an explicit user runtime.
  if $worldcode_live && [[ ! -v OPENCV_OPENCL_RUNTIME ]]; then
    export OPENCV_OPENCL_RUNTIME=disabled
  fi
fi
if $realtime; then
  mode+=(--features "$features")
else
  mode+=(--no-realtime-priority)
fi
build_dir="$root/build"
display=(--gui --autoplay)
if ! $gui; then
  display=(--no-gui)
  if [[ -x "$root/build-headless/extras/tiger_vslam" ]]; then
    build_dir="$root/build-headless"
  fi
fi
if $offline; then display+=(--offline-imu); fi
if $exit_on_finish; then display+=(--exit-on-finish); fi
if $compare; then display+=(--compare-loop-models); fi
binary=${TIGER_VSLAM_BIN:-"$build_dir/extras/tiger_vslam"}
if [[ ! -x "$binary" ]]; then
  echo "未找到程序 $binary，请先构建 tiger_vslam 或设置 TIGER_VSLAM_BIN。" >&2
  exit 1
fi
# The Qt and headless binaries are built independently. A timestamp alone
# doesn't establish incompatibility, so keep the normal launch path.
if [[ -z ${TIGER_VSLAM_BIN:-} &&
      ( "$root/src/pipeline/stereo_pipeline_config.cpp" -nt "$binary" ||
        "$root/src/app/euroc_cli.cpp" -nt "$binary" ) ]]; then
  printf '程序 %s 早于配置或参数解析代码。若出现未知配置项或参数，请更新对应程序。\n' "$binary" >&2
  printf '  cmake --build %q --target tiger_vslam -j2\n' "$build_dir" >&2
fi
terminal=()
if $smooth; then
  terminal=(--imu --imu-solver "${solver:-multiview}" --imu-rounds 1 --global-iterations "${iterations:-10}")
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
settings="$root/config/vislam-accuracy-$camera.yaml"
# Match DetectEurocImageMode. A monocular run must not inspect cam1,
# even if that sensor exists and uses a different camera model.
sensors=("$1/cam0/sensor.yaml")
if [[ $camera == stereo ]]; then sensors+=("$1/cam1/sensor.yaml"); fi
for sensor in "${sensors[@]}"; do
  if [[ -f $sensor ]] && grep -Eq '^[[:space:]]*distortion_model:[[:space:]]*(equidistant|kb4)([[:space:]#]|$)' "$sensor"; then
    if [[ $camera == mono ]]; then
      settings="$root/config/vislam-accuracy-fisheye-mono.yaml"
    else
      settings="$root/config/vislam-accuracy-fisheye.yaml"
    fi
    break
  fi
done
if $worldcode; then
  if [[ $camera == mono ]]; then
    settings="$root/config/vislam-worldcode-fisheye-mono.yaml"
  else
    settings="$root/config/vislam-worldcode-fisheye.yaml"
  fi
fi
# Bound synchronous VI work independently of the image tracks used for
# initialization, IMU recovery and loop verification. A raw right image
# contributes both pixel coordinates and needs its own projection.
if [[ $history == async && $camera == stereo ]]; then
  if $worldcode_live; then
    mode+=(--no-cross-keyframe-landmarks --local-ba-max-points 140 --local-ba-max-observations 1024)
  elif [[ $settings == "$root/config/vislam-accuracy-fisheye.yaml" ||
        $settings == "$root/config/vislam-worldcode-fisheye.yaml" ]]; then
    mode+=(--local-ba-max-points 180 --local-ba-max-observations 1450)
  else
    mode+=(--local-ba-max-points 200 --local-ba-max-observations 1650)
  fi
fi
# Raw monocular projection and broad optical flow benefit from one helper.
# Preserve single-threaded accumulation in the pinhole and replay profiles.
stage_threads=1
if $worldcode_live || { [[ $history == async && $camera == mono &&
    ($settings == "$root/config/vislam-accuracy-fisheye-mono.yaml" ||
     $settings == "$root/config/vislam-worldcode-fisheye-mono.yaml") ]] && ! $offline; }; then
  stage_threads=2
fi
window=(--ba-window 8 --ba-iterations 4)
backend_threads=$stage_threads
if $kitti; then
  stage_threads=2
  # Keep the solver's accumulation order identical in GUI and offline VIO.
  backend_threads=1
  # At ~10 Hz the forward-facing camera needs a broader supply of tracks.
  # Set explicit BA limits instead of the compact EuRoC 20 Hz defaults.
  if [[ $camera == mono ]]; then
    settings="$root/config/kitti00-vio.yaml"
    mode=(--monocular --features 850 --no-realtime-priority --tracking-max-observations 450
          --local-ba-max-points 1800 --local-ba-max-observations 12000)
  else
    settings="$root/config/kitti00-vio-stereo.yaml"
    mode=(--stereo-cycle --features 650 --no-realtime-priority --tracking-max-observations 450
          --local-ba-max-points 900 --local-ba-max-observations 6000)
  fi
  window=(--ba-window 7 --ba-iterations 5)
fi
args=(--euroc-dir "$1" --image-mode auto "${mode[@]}" --cv-threads "$stage_threads"
      --backend-threads "$backend_threads" "${window[@]}" --visual-sigma 0.5
      --loop-features 500 --async-loop-keyframe-stride 1
      --loop-model "$loop" --history-mode "$history"
      --async-loop-max-queue-wait-ms 0 --profile-frontend
      --record-online-odometry "${overrides[@]}" "${display[@]}" "${terminal[@]}" "${sensor_args[@]}")
if $check_config; then args+=(--check-config); fi
if [[ -z $repeat ]]; then
  exec "$binary" "${args[@]}" --config "$settings" --output "$2"
fi

# Keep repeat sets separate. A build or configuration change invalidates
# comparisons between runs even if the dataset directory is unchanged.
mkdir -p -- "$(dirname -- "$2")"
mkdir -- "$2"
out=$(realpath "$2")
cp -- "$settings" "$out/settings.yaml"
sha256sum -- "$binary" "$out/settings.yaml" >"$out/inputs.sha256"
for ((i=1; i<=repeat; ++i)); do
  dir="$out/run-$i"
  mkdir -- "$dir"
  echo "Tiger VISLAM $i / $repeat"
  sha256sum --check --status "$out/inputs.sha256"
  { time -p "$binary" "${args[@]}" --config "$out/settings.yaml" --output "$dir" \
      >"$dir/console.log" 2>&1; } 2>"$dir/timing.txt" || {
    tail -n 12 "$dir/console.log" >&2
    exit 1
  }
  head -n 1 "$dir/timing.txt"
done
