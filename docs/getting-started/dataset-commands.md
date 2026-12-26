# MH、KITTI 与原始鱼眼数据集运行命令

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
| KITTI 00 | 4541 | 4541 | 矫正针孔 | 纯视觉、单目或双目 VIO，可加 GNSS |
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

## KITTI 00

### 单目 VIO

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
