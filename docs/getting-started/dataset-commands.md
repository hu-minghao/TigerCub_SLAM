# MH、KITTI、苏州录包与原始鱼眼数据集运行命令

ISuit-V3 单目和双目滚动快门数据的时间戳配对、掩码、逐行校正和启动命令见 [WorldCode 数据指南](worldcode.md)。

在 Bash 中进入工程根目录。以下路径对应当前开发机。若已有本次源码编译的可执行文件，可直接选一行回放。所有示例均使用完整输入，每行独立运行一次。输出目录按序列、传感器和运行模式区分，重复运行时请替换末尾目录名以保留旧结果。

```bash
cd "$HOME/orca/workspaces/learn_vslam/Tiger_VSLAM"
# 显示 Qt 窗口
cmake --build build --target tiger_vslam -j2
# 无界面回放
cmake --build build-headless --target tiger_vslam -j2
```

首次构建可参考 [README](../../README.md#桌面构建)。已设置 `TIGER_VSLAM_BIN` 时，VI 脚本会优先使用该路径。想恢复默认选择可执行 `unset TIGER_VSLAM_BIN`。

若运行 `--gui` 时遇到 `Unknown or duplicate backend key multiview_odometry`，先检查所用 YAML 中该键是否只出现一次。随附精度配置需要保留 `multiview_odometry: true`。默认情况下，`--gui` 使用 `build/extras/tiger_vslam`，无界面运行优先使用 `build-headless/extras/tiger_vslam`。两个构建目录相互独立。若只更新了无界面程序，请执行上面的桌面编译命令，再重试原命令。

在 VI 命令中加上 `--check-config` 可让所选程序校验启动参数、相机模型选择和后端 YAML。看到 `Configuration OK` 即通过。此检查不会打开窗口、回放图像或写入输出目录，也不检查整段数据的完整性。去掉该选项即可回放。

```bash
./scripts/run_vislam_accuracy.sh --monocular --gui --check-config \
  "$HOME/data/euroc/MH_01_easy/mav0" results/mh01-vi-mono-gui
```

| 数据集 | 左图帧数 | 同步双目对 | 图像模型 | 输入 |
|---|---:|---:|---|---|
| EuRoC MH_01_easy | 3682 | 3682 | 矫正针孔 | 视觉或视觉惯性 |
| EuRoC MH_04_difficult | 2033 | 2032 | 矫正针孔 | 视觉或视觉惯性 |
| 苏州 vins / vins2 | 4901 / 4173 | — | 针孔 mono8 | 单目 VI，ROS 1 bag |
| KITTI 00 | 4541 | 4541 | 矫正针孔 | 纯视觉、完整车载 VISLAM、单目或双目 VIO，可加 GNSS |
| TUM VI Corridor4 | 1927 | 1927 | 原始 KB4 鱼眼 | 视觉或视觉惯性 |
| TUM VI Room1 | 2821 | 2821 | 原始 KB4 鱼眼 | 视觉或视觉惯性 |
| EuRoC V2_01_easy | 2280 | 2280 | 矫正针孔 | 视觉或视觉惯性 |

Room1 和 V2_01 的本机路径位于 `/tmp`，临时目录清理后要重新准备数据。KITTI 00 和 Corridor4 的图像由仓库适配目录中的符号链接接入。换机器时请参照[数据准备说明](../../data/README.md)。

## 运行模式

- **只看在线轨迹**可选 `--gui --online-only`。窗口自动播放，空格暂停或继续。会完整处理序列，跳过结束时的全程多视图 VI 优化。
- **查看在线和终局结果**可选 `--gui`。带界面和无界面默认都按传感器时钟运行，并异步求解历史图。**复现离线精度配置**可在无界面命令中显式加上 `--offline-imu`，默认同步求解历史图。
- **比较回环模型**可用 `--online-only --compare-loop-models`。默认发布 4DoF 结果，同时记录 SE(3) 以及校正前的同曝光轨迹。参见[在线回环与实时性评测](../design/vislam-online-loops.md)。
- [精度脚本](../../scripts/run_vislam_accuracy.sh)按相机标定自动选择针孔或 KB4 参数，默认双目，`--monocular` 只用左目和 IMU。四个精度配置均使用 10 Hz 短窗和多视图历史图。相机与 IMU 的时间偏移和外参采用固定标定。
- [纯视觉配置](../../config/visual.yaml)关闭 IMU。单目纯视觉轨迹具有尺度不确定性。KITTI 00 的 VIO 输入另行接入 OXTS。

## EuRoC MH_01_easy

### 视觉惯性

```bash
# 可视化，只做在线估计，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --gui --online-only "$HOME/data/euroc/MH_01_easy/mav0" results/mh01-vi-mono-preview
./scripts/run_vislam_accuracy.sh --gui --online-only "$HOME/data/euroc/MH_01_easy/mav0" results/mh01-vi-stereo-preview

# 可视化，包含终局优化，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --gui "$HOME/data/euroc/MH_01_easy/mav0" results/mh01-vi-mono-gui
./scripts/run_vislam_accuracy.sh --gui "$HOME/data/euroc/MH_01_easy/mav0" results/mh01-vi-stereo-gui

# 无界面，包含终局优化，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular "$HOME/data/euroc/MH_01_easy/mav0" results/mh01-vi-mono-full
./scripts/run_vislam_accuracy.sh "$HOME/data/euroc/MH_01_easy/mav0" results/mh01-vi-stereo-full

# 无界面，只做在线估计，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --online-only "$HOME/data/euroc/MH_01_easy/mav0" results/mh01-vi-mono-online
./scripts/run_vislam_accuracy.sh --online-only "$HOME/data/euroc/MH_01_easy/mav0" results/mh01-vi-stereo-online
```

### 纯视觉

```bash
# 可视化，第一行单目，第二行双目
./build/extras/tiger_vslam --euroc-dir "$HOME/data/euroc/MH_01_easy/mav0" --config config/visual.yaml --image-mode rectified --monocular --gui --autoplay --output results/mh01-visual-mono-gui
./build/extras/tiger_vslam --euroc-dir "$HOME/data/euroc/MH_01_easy/mav0" --config config/visual.yaml --image-mode rectified --stereo-cycle --gui --autoplay --output results/mh01-visual-stereo-gui

# 无界面，第一行单目，第二行双目
./build-headless/extras/tiger_vslam --euroc-dir "$HOME/data/euroc/MH_01_easy/mav0" --config config/visual.yaml --image-mode rectified --monocular --no-gui --output results/mh01-visual-mono-full
./build-headless/extras/tiger_vslam --euroc-dir "$HOME/data/euroc/MH_01_easy/mav0" --config config/visual.yaml --image-mode rectified --stereo-cycle --no-gui --output results/mh01-visual-stereo-full
```

## EuRoC MH_04_difficult

### 视觉惯性

```bash
# 可视化，只做在线估计，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --gui --online-only "$HOME/data/MH_04_difficult/mav0" results/mh04-vi-mono-preview
./scripts/run_vislam_accuracy.sh --gui --online-only "$HOME/data/MH_04_difficult/mav0" results/mh04-vi-stereo-preview

# 可视化，包含终局优化，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --gui "$HOME/data/MH_04_difficult/mav0" results/mh04-vi-mono-gui
./scripts/run_vislam_accuracy.sh --gui "$HOME/data/MH_04_difficult/mav0" results/mh04-vi-stereo-gui

# 无界面，包含终局优化，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular "$HOME/data/MH_04_difficult/mav0" results/mh04-vi-mono-full
./scripts/run_vislam_accuracy.sh "$HOME/data/MH_04_difficult/mav0" results/mh04-vi-stereo-full

# 无界面，只做在线估计，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --online-only "$HOME/data/MH_04_difficult/mav0" results/mh04-vi-mono-online
./scripts/run_vislam_accuracy.sh --online-only "$HOME/data/MH_04_difficult/mav0" results/mh04-vi-stereo-online
```

### 纯视觉

```bash
# 可视化，第一行单目，第二行双目
./build/extras/tiger_vslam --euroc-dir "$HOME/data/MH_04_difficult/mav0" --config config/visual.yaml --image-mode rectified --monocular --gui --autoplay --output results/mh04-visual-mono-gui
./build/extras/tiger_vslam --euroc-dir "$HOME/data/MH_04_difficult/mav0" --config config/visual.yaml --image-mode rectified --stereo-cycle --gui --autoplay --output results/mh04-visual-stereo-gui

# 无界面，第一行单目，第二行双目
./build-headless/extras/tiger_vslam --euroc-dir "$HOME/data/MH_04_difficult/mav0" --config config/visual.yaml --image-mode rectified --monocular --no-gui --output results/mh04-visual-mono-full
./build-headless/extras/tiger_vslam --euroc-dir "$HOME/data/MH_04_difficult/mav0" --config config/visual.yaml --image-mode rectified --stereo-cycle --no-gui --output results/mh04-visual-stereo-full
```

## 苏州单目 VI

在工程根目录的 Bash 终端中运行。需要 ROS 1 Noetic 的 Python 模块、NumPy 和 PyYAML。读取本地文件无需启动 roscore 或 rosbag play。两行启动命令各跑一包，关闭第一个窗口后再运行第二个。

```bash
source /opt/ros/noetic/setup.bash
cfg="$HOME/vslam/catkin_vins_fusion_ws/yuanxiang/yuanxiang_mono_imu_config.yaml"

./scripts/run_vislam_accuracy.sh --vins-mono "$cfg" --vehicle-ground --gui \
  "$HOME/data/suzhou_vins_image.bag" "results/suzhou-1-$(date +%Y%m%d-%H%M%S)"

./scripts/run_vislam_accuracy.sh --vins-mono "$cfg" --vehicle-ground --gui \
  "$HOME/data/suzhou_vins2_image.bag" "results/suzhou-2-$(date +%Y%m%d-%H%M%S)"
```

- `--vins-mono` 读取主 YAML 和相对路径 `cam0_calib`，自动选择针孔单目 VI。支持未压缩的 ROS 1 v2.0 录包、紧密排列的 `sensor_msgs/Image` 单通道 `mono8` 和 `sensor_msgs/Imu`。话题名取自 YAML。首次运行在 `results/datasets/vins-mono` 建立小索引，后续按字节范围读原包。可设置 `TIGER_VINS_CACHE_DIR` 改变索引位置。保留原包及其路径。
- 这两段适合加 `--vehicle-ground`。从静止起步，路面和相机高度相对稳定。手持、楼梯、相机高度频繁变化或无可见地面时去掉此项。程序先检查静止 IMU 和静止图像，失败时保留普通单目 VI 初始化。
- 以上两条命令默认启用成熟地图点重匹配和空间选帧。加 `--no-spatial-keyframes` 可单独恢复按时间补帧，保留成熟点重匹配、地面标定和回环。加 `--no-mono-map-matching` 会关闭长轨迹重测和漏跟点搜索，空间选帧默认随之关闭。两项可独立指定。其他单目 VI 可加 `--mono-map-matching` 试用，双目 VI 可以单独加 `--spatial-keyframes`。参见[快照选帧对照](../benchmarks/suzhou-mono-vi-2026-12-27/spatial.md)。
- YAML 中的 `freq: 15` 选择约 15 Hz 图像，保留全部 100 Hz IMU。加 `--image-rate-hz 0` 可使用所有约 30 Hz 图像。外参优化及时间估计分别跟随 `estimate_extrinsic`、`estimate_td`。固定时差可加 `--fixed-imu-offset`，用 `--imu-offset-s` 指定秒数。时间约定为 `t_imu = t_cam + td`。
- 默认使用异步历史图和重力对齐的 4DoF 在线回环。去掉 `--gui` 可无界面运行。`--loop-model off` 关闭位姿图回环，再加 `--no-revisits` 可关闭独立的跨时段重访。局部地图、短窗 VIBA 和多视图历史图仍在工作。
- `--vins-mono` 配合 `--vehicle-ground` 默认使用 `--final-policy auto`。有确认的回环或有效的全程地面尺度标定才执行终局求解。`--final-policy on-loop` 仅在有确认回环时求解，`--final-policy always` 强制求解。`--online-only` 跳过终局求解，可单独与任一回环模型组合。
- 外部 RTK 仅供位置评价。命令中加 `--rtk-reference "$HOME/vslam/catkin_vins_fusion_ws/output/rtk_trj.txt"` 对应第一包，`--rtk-reference "$HOME/vslam/catkin_vins_fusion_ws/output/rtk_trj_2"` 对应第二包。评测需要 SciPy，结果写入输出目录的 `rtk_evaluation.json`。GUI 在三维轨迹的“参考”图层叠加轨迹，不启用 GNSS 融合。
- 查看[外部 RTK 对照与复现命令](../benchmarks/suzhou-mono-vi-2026-12-27/rtk.md)、[局部地图和快照选帧](../design/mono-vi-local-map.md)、[起步标定](../benchmarks/suzhou-mono-vi-2026-12-27/report.md)和[在线回环核对方法](../design/vislam-online-loops.md#如何核对在线回环)。

## KITTI 00

### 单目 VISLAM 全流程

[准备原始 IMU 和左图](../../data/README.md#kitti-00-单目-vio)后，在仓库根目录执行。图像只读 `cam0`，不启用 GNSS。默认按 IMU 时钟回放，在线运行短窗、异步多视图历史图和重力对齐的 4DoF 回环。播放结束后执行分段多视图视觉惯性联合优化。

```bash
MAV0=results/datasets/kitti00-vio/mav0
OUT="results/kitti00-vislam-$(date +%Y%m%d-%H%M%S)"
./scripts/run_vislam_accuracy.sh --kitti00-vislam --monocular --gui --exit-on-finish \
  "$MAV0" "$OUT"
python3 scripts/compare_vislam_repeats.py "$MAV0" --kitti --include-pre-loop \
  --include-imu --tiger "$OUT" --csv "$OUT/metrics.csv"
```

无界面时同时去掉 `--gui` 和 `--exit-on-finish`。需要加速回放时用 `--offline-imu --history-mode async`。只加 `--offline-imu` 会切换到同步历史图。分开查看 `native` 中的在线机体位姿、回环前位姿、IMU 包里程计和终局结果，`common` 使用它们共同覆盖的时间戳。[全序列实测与断流检查](../benchmarks/vehicle-vi-2026-12-26/report.md)列出各自的统计范围。

| 选项 | 行为 |
|---|---|
| `--online-only` | 关闭终局优化，在线历史图与回环仍可用 |
| `--ba-window N` | 设置短窗活动关键帧上限，至少 2。最近普通帧单独保留，不改变异步历史图容量 |
| `--loop-model off` 或 `--loop-model se3` | 关闭在线回环或改用六自由度约束 |
| `--no-vehicle-ground` | 不使用路面观测估计相机高度，适合路面不可见或支架高度可变的场景 |
| `--no-track-outliers` | 关闭额外的运动一致性检查 |
| `--calibrate-camera-imu` | 按运动激励分别放开相机外参和时差，配合 `--fixed-imu-offset` 可固定时差 |
| `--vehicle-vi` | 其他车载设备用它替换 `--kitti00-vislam`。默认时差为零，用 `--imu-offset-s` 指定本机值 |

KITTI 00 默认为固定时差 `t_imu = t_cam0 + 0.055 s`，相机外参取标定文件。[单目车载配置](../../config/vislam-vehicle-mono.yaml)的噪声倍数是本次实验的工程参数。其他设备应配置各自的 IMU 噪声和时钟，按安装情况决定是否使用路面和车轴速度约束。

单目车载模式在 IMU 断流时保持视觉跟踪和局部 BA。若断流前的相机位移与历史图深度给出一致的尺度，程序会在最长 2 秒内按该尺度换算新增的视觉位移。失去连续跟踪、重新定位或恢复惯性测量都会结束这次接续。`visual_gap.csv` 记录初始化后缺少 IMU 时的曝光时间、跟踪标记和位移倍率，倍率为 1 表示沿用原始视觉位移。这段时间内没有实测 IMU 包就不发布逐包里程计。

### 单目 VIO（原有轻量模式）

首次运行请先[准备 KITTI 00 原始 IMU 和左图](../../data/README.md#kitti-00-单目-vio)。`--kitti00-vio` 已指定单目、仅在线、关闭回环。选择下面任意一条运行命令。桌面窗口可用空格暂停，另加 `--exit-on-finish` 会在回放结束后自动退出。

```bash
MAV0=results/datasets/kitti00-vio/mav0
OUT="results/kitti00-vio-$(date +%Y%m%d-%H%M%S)"
# 可视化
./scripts/run_vislam_accuracy.sh --kitti00-vio --gui "$MAV0" "$OUT"
# 或无界面
./scripts/run_vislam_accuracy.sh --kitti00-vio "$MAV0" "$OUT"
```

[KITTI 配置](../../config/kitti00-vio.yaml)使用约 10 Hz 的左目和约 100 Hz 的 IMU。按左目相对旋转与积分角速度的时序匹配设定 55 ms 初值，允许初始化时在运动可观测的情况下微调。相机外参固定。单目尺度确认之前只跟踪图像。原始数据中有 IMU 断流，高频流不会跨缺口插入虚构的测量。

本配置让在线视觉惯性短窗直接提供里程计锚点，保留局部 BA，关闭历史图、回环和结束后的全局优化。联合求解的目标频率为 10 Hz，匹配左目帧率。默认按传感器时钟回放。只有无界面运行时可以追加 `--offline-imu` 加速计算。

车辆运动中很难从匀速直行估计尺度。`mono_scale_window_s: 6.0` 让初始化等待有效运动，并要求两次尺度和重力解一致。运行中，短窗取同一个地图版本中的相机位移，与连续 IMU 区间内的积分结果比较。消去初速度和常加速度分量后，只在多个时间跨度和连续两次检查都支持修正时更新尺度。以当前 IMU 位置为中心重建滑窗，丢弃旧尺度下的边缘化先验。建点与重观测的距离门限换算成米。断流期间保留视觉跟踪，恢复时用初始偏置和随机游走方差重新约束短窗。

运行完后可用下列命令评测。查看 `native` 下的 `tiger/odom`，对应 `online_poses.csv` 中首次发布的 `odom_from_body`。机体轨迹只做一次全程 SE(3) 对齐，保留绝对尺度误差。高频流在 `continuity` 下的 `imu_packets.all_packets`，按时间偏移换回相机时钟后评测。两秒 RPE 使用最近实际样本，容差为半个采样周期。图像帧对通常间隔约 1.97 秒。`trajectory.csv` 和 `trajectory_imu.csv` 使用结束时地图及其尺度，不能代替逐帧发布的 VIO 结果。

```bash
python3 scripts/compare_vislam_repeats.py "$MAV0" --kitti --include-imu \
  --tiger "$OUT" --csv "$OUT/kitti-scores.csv" > "$OUT/kitti-scores.json"
python3 scripts/vislam_runtime_report.py "$OUT"
```

### 单目或双目 VIO 加 GNSS

[准备接收机数据](../../data/README.md#kitti-00-可选-gnss)后运行。加 `--gvins` 会自动选择 `gnss0/sensor.yaml` 的模式。单独运行 `--kitti00-vio` 仍然只用左图和 IMU。双目请先[补齐右图](../../data/README.md#kitti-00-双目-vio)，选用 `--stereo`。两种相机均可单独选择是否加 `--gnss-joint` 联合求解。

```bash
MAV0=results/datasets/kitti00-vio/mav0
OUT="results/kitti00-gvins-$(date +%Y%m%d-%H%M%S)"
./scripts/run_vislam_accuracy.sh --kitti00-vio --gvins --gui "$MAV0" "$OUT"
STEREO="results/kitti00-stereo-gvins-$(date +%Y%m%d-%H%M%S)"
./scripts/run_vislam_accuracy.sh --kitti00-vio --stereo --gvins --gnss-joint --gui "$MAV0" "$STEREO"
python3 scripts/compare_vislam_repeats.py "$MAV0" --kitti --include-gnss \
  --tiger "$OUT" --csv "$OUT/global-scores.csv" > "$OUT/global-scores.json"
```

三维视图会把轨迹与道路、建筑对齐。绿线为 GVINS 融合机体轨迹，勾选“原始 GNSS”可叠加蓝色接收机位置解。右侧可以查看卫星数和接收机精度。已有旧版数据可[补充质量文件](../../data/README.md#kitti-00-可选-gnss)。默认优先使用本地底图，缺图时下载当前可见区域的 OpenStreetMap 瓦片，会向服务方透露大致位置。禁止联网可加 `--gnss-map offline`。更多选项见[接收机与可视化说明](../design/gnss-visual-inertial.md)。评测对比 `online` 下相同时间戳的机体位姿。KITTI 的 OXTS 位置与参考轨迹同源。

### 纯视觉

```bash
# 可视化，第一行单目，第二行双目
./build/extras/tiger_vslam --euroc-dir "data/adapters/kitti00/mav0" --config config/visual.yaml --image-mode rectified --monocular --gui --autoplay --output results/kitti00-visual-mono-gui
./build/extras/tiger_vslam --euroc-dir "data/adapters/kitti00/mav0" --config config/visual.yaml --image-mode rectified --stereo-cycle --gui --autoplay --output results/kitti00-visual-stereo-gui

# 无界面，第一行单目，第二行双目
./build-headless/extras/tiger_vslam --euroc-dir "data/adapters/kitti00/mav0" --config config/visual.yaml --image-mode rectified --monocular --no-gui --output results/kitti00-visual-mono-full
./build-headless/extras/tiger_vslam --euroc-dir "data/adapters/kitti00/mav0" --config config/visual.yaml --image-mode rectified --stereo-cycle --no-gui --output results/kitti00-visual-stereo-full
```

## TUM VI Corridor4

### 视觉惯性

```bash
# 可视化，只做在线估计，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --gui --online-only "data/adapters/tumvi_corridor4/mav0" results/corridor4-vi-mono-preview
./scripts/run_vislam_accuracy.sh --gui --online-only "data/adapters/tumvi_corridor4/mav0" results/corridor4-vi-stereo-preview

# 可视化，包含终局优化，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --gui "data/adapters/tumvi_corridor4/mav0" results/corridor4-vi-mono-gui
./scripts/run_vislam_accuracy.sh --gui "data/adapters/tumvi_corridor4/mav0" results/corridor4-vi-stereo-gui

# 无界面，包含终局优化，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular "data/adapters/tumvi_corridor4/mav0" results/corridor4-vi-mono-full
./scripts/run_vislam_accuracy.sh "data/adapters/tumvi_corridor4/mav0" results/corridor4-vi-stereo-full

# 无界面，只做在线估计，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --online-only "data/adapters/tumvi_corridor4/mav0" results/corridor4-vi-mono-online
./scripts/run_vislam_accuracy.sh --online-only "data/adapters/tumvi_corridor4/mav0" results/corridor4-vi-stereo-online
```

### 纯视觉

```bash
# 可视化，第一行单目，第二行双目
./build/extras/tiger_vslam --euroc-dir "data/adapters/tumvi_corridor4/mav0" --config config/visual.yaml --image-mode raw --monocular --gui --autoplay --output results/corridor4-visual-mono-gui
./build/extras/tiger_vslam --euroc-dir "data/adapters/tumvi_corridor4/mav0" --config config/visual.yaml --image-mode raw --anchor-tracking --stereo-cycle --gui --autoplay --output results/corridor4-visual-stereo-gui

# 无界面，第一行单目，第二行双目
./build-headless/extras/tiger_vslam --euroc-dir "data/adapters/tumvi_corridor4/mav0" --config config/visual.yaml --image-mode raw --monocular --no-gui --output results/corridor4-visual-mono-full
./build-headless/extras/tiger_vslam --euroc-dir "data/adapters/tumvi_corridor4/mav0" --config config/visual.yaml --image-mode raw --anchor-tracking --stereo-cycle --no-gui --output results/corridor4-visual-stereo-full
```

## TUM VI Room1

### 视觉惯性

```bash
# 可视化，只做在线估计，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --gui --online-only "/tmp/tiger-vi-accuracy/room1/mav0" results/room1-vi-mono-preview
./scripts/run_vislam_accuracy.sh --gui --online-only "/tmp/tiger-vi-accuracy/room1/mav0" results/room1-vi-stereo-preview

# 可视化，包含终局优化，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --gui "/tmp/tiger-vi-accuracy/room1/mav0" results/room1-vi-mono-gui
./scripts/run_vislam_accuracy.sh --gui "/tmp/tiger-vi-accuracy/room1/mav0" results/room1-vi-stereo-gui

# 无界面，包含终局优化，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular "/tmp/tiger-vi-accuracy/room1/mav0" results/room1-vi-mono-full
./scripts/run_vislam_accuracy.sh "/tmp/tiger-vi-accuracy/room1/mav0" results/room1-vi-stereo-full

# 无界面，只做在线估计，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --online-only "/tmp/tiger-vi-accuracy/room1/mav0" results/room1-vi-mono-online
./scripts/run_vislam_accuracy.sh --online-only "/tmp/tiger-vi-accuracy/room1/mav0" results/room1-vi-stereo-online
```

### 纯视觉

```bash
# 可视化，第一行单目，第二行双目
./build/extras/tiger_vslam --euroc-dir "/tmp/tiger-vi-accuracy/room1/mav0" --config config/visual.yaml --image-mode raw --monocular --gui --autoplay --output results/room1-visual-mono-gui
./build/extras/tiger_vslam --euroc-dir "/tmp/tiger-vi-accuracy/room1/mav0" --config config/visual.yaml --image-mode raw --anchor-tracking --stereo-cycle --gui --autoplay --output results/room1-visual-stereo-gui

# 无界面，第一行单目，第二行双目
./build-headless/extras/tiger_vslam --euroc-dir "/tmp/tiger-vi-accuracy/room1/mav0" --config config/visual.yaml --image-mode raw --monocular --no-gui --output results/room1-visual-mono-full
./build-headless/extras/tiger_vslam --euroc-dir "/tmp/tiger-vi-accuracy/room1/mav0" --config config/visual.yaml --image-mode raw --anchor-tracking --stereo-cycle --no-gui --output results/room1-visual-stereo-full
```

## EuRoC V2_01_easy

### 视觉惯性

```bash
# 可视化，只做在线估计，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --gui --online-only "/tmp/tiger-vi-accuracy/V2_01_easy/mav0" results/v201-vi-mono-preview
./scripts/run_vislam_accuracy.sh --gui --online-only "/tmp/tiger-vi-accuracy/V2_01_easy/mav0" results/v201-vi-stereo-preview

# 可视化，包含终局优化，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --gui "/tmp/tiger-vi-accuracy/V2_01_easy/mav0" results/v201-vi-mono-gui
./scripts/run_vislam_accuracy.sh --gui "/tmp/tiger-vi-accuracy/V2_01_easy/mav0" results/v201-vi-stereo-gui

# 无界面，包含终局优化，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular "/tmp/tiger-vi-accuracy/V2_01_easy/mav0" results/v201-vi-mono-full
./scripts/run_vislam_accuracy.sh "/tmp/tiger-vi-accuracy/V2_01_easy/mav0" results/v201-vi-stereo-full

# 无界面，只做在线估计，第一行单目，第二行双目
./scripts/run_vislam_accuracy.sh --monocular --online-only "/tmp/tiger-vi-accuracy/V2_01_easy/mav0" results/v201-vi-mono-online
./scripts/run_vislam_accuracy.sh --online-only "/tmp/tiger-vi-accuracy/V2_01_easy/mav0" results/v201-vi-stereo-online
```

### 纯视觉

```bash
# 可视化，第一行单目，第二行双目
./build/extras/tiger_vslam --euroc-dir "/tmp/tiger-vi-accuracy/V2_01_easy/mav0" --config config/visual.yaml --image-mode rectified --monocular --gui --autoplay --output results/v201-visual-mono-gui
./build/extras/tiger_vslam --euroc-dir "/tmp/tiger-vi-accuracy/V2_01_easy/mav0" --config config/visual.yaml --image-mode rectified --stereo-cycle --gui --autoplay --output results/v201-visual-stereo-gui

# 无界面，第一行单目，第二行双目
./build-headless/extras/tiger_vslam --euroc-dir "/tmp/tiger-vi-accuracy/V2_01_easy/mav0" --config config/visual.yaml --image-mode rectified --monocular --no-gui --output results/v201-visual-mono-full
./build-headless/extras/tiger_vslam --euroc-dir "/tmp/tiger-vi-accuracy/V2_01_easy/mav0" --config config/visual.yaml --image-mode rectified --stereo-cycle --no-gui --output results/v201-visual-stereo-full
```

## 结果文件

| 文件 | 内容 |
|---|---|
| `online_poses.csv` | 图像时刻首次发布的机体里程计 `odom_from_body` 和地图位姿 `map_from_body` |
| `imu_odometry.csv` | IMU 采样时刻的机体位姿、速度及分段编号 |
| `trajectory_imu.csv` | 完成终局多视图优化后的机体轨迹，评价终局时应确认输出了 `multiview.csv` |
| `trajectory.csv`、`trajectory.tum` | 相机轨迹 |
| `vislam.csv`、`metric_history.csv` | 视觉惯性短窗及历史图的诊断信息 |

在线和终局轨迹的评价方式见[多视图 VISLAM 说明](../design/vislam-multiview.md)。只运行纯视觉时请查看相机轨迹。
