# 运行 TARS worldcode 数据（ISuit-V3 双目鱼眼）

本页说明如何把一条 TARS `worldcode_*` 采集数据适配为 TigerCub SLAM 的双目鱼眼输入，并在本机带界面运行。
以 `ISuit-V3-01350F61` 的 FPV 双目为例。

## 1. 数据对应关系

worldcode 的 `datacore_data/` 每路相机一般有 `<channel>.mp4`（原始）、`<channel>_960.mp4`、
`<channel>_480.mp4` 多档编码，并附 `<channel>_960.json` 逐帧索引（`frame_timestamps_ns`）；
部分 worldcode（如 `problem_viz` 下的数据）只有 1920×1536 原始 `mp4` + `.json`，此时
脚本会按 `--scale` 用 ffmpeg 缩放到 960×768 再解码。
标定分辨率是 1920×1536，`_960` 视频为 960×768，因此内参要按 0.5 缩放。

可选双目对（`scripts/prepare_worldcode_stereo.py --pair`）：

| 名称 | 左目 | 右目 |
| --- | --- | --- |
| `fpv` | `mipi-fpv-left-camera` | `mipi-fpv-right-camera` |
| `left-hand` | `camera-rtsp-ll-hand` | `camera-rtsp-lr-hand` |
| `right-hand` | `camera-rtsp-rl-hand` | `camera-rtsp-rr-hand` |

## 2. 标定来源

使用飞书「标定文件查询接口说明」中的接口，按 SN + 采集日期取该日期之前最近一次标定：

```bash
curl -s 'https://open.tars-ai.com/api/v1/device/resource/file/calib' \
  -H 'X-Internal-Token: <wiki 中的内部 token>' \
  -H 'Content-Type: application/json' \
  -d '{"sn":"01350F61","name":"","date":"20261028","resourceType":"calibration"}'
```

返回的 `storageUrl` 是官方 `calibData_final.yaml`。脚本会自动完成查询、下载，并把其中的
`IntMat` / `DistCoeff`（`Model: fisheye`，即 KB4）与 `Ext` 四元数外参转成 TigerCub 的
`stereo.yaml`（`model: equidistant`，`T_body_from_cam0/1`）。SN 从 worldcode 目录名解析，
必须大写；查不到时用 `--sn/--date` 覆盖，或 `--calib-yaml` 直接指定已下载的 YAML。

## 3. 生成数据集

```bash
python3 scripts/prepare_worldcode_stereo.py \
  --worldcode /home/tars/hmh/data/oss/worldcode_ISuit-V3-01350F61_2026-10-28-15-23-14_0_vlta_reorg_sample_1-0 \
  --out /home/tars/hmh/data/vslam/isuit_v3_01350f61_fpv_960 \
  --pair fpv --scale 0.5
```

输出 `<out>/left|right/*.png`、`stereo.csv`（左侧逐帧时间戳）、`stereo.yaml` 与
`frame_pairs.json`（左右源帧号配对）。**时间戳以 worldcode 的
`datacore_data/<channel>[_960].index.parquet` 与同名 `.json` 中的
`frame_timestamps_ns` 为准，左右帧按该时间戳配对而不是按流下标直接配对**。脚本优先
读取所选视频对应的 `<video_stem>.index.parquet`，其次 `<channel>.index.parquet`，
并与 JSON 的 `frame_timestamps_ns` 交叉校验（不一致时打印差异并以 parquet 为准），
最后在 10 ms 容差内做最近时间戳匹配。fpv 双目同步良好（偏移 0 帧）；手部相机常出现
1 帧、2 帧（约 33/67 ms）甚至整段 28 帧（约 0.93 s 时钟差）的流起始偏移，按流下标
配对会把错误时刻的右图配给左图，导致双目几何失效、右目观测大面积不一致。脚本把
匹配后的左右图按紧凑输出下标写出；`--keep-frames` 通过 `frame_pairs.json` 校验配对
一致后才复用旧帧。部分 worldcode（如 0135051C 左手）仅有一路含 `_960` 视频，脚本
会在左右视频原生分辨率不一致时选用共同可用的最高原生分辨率（如 1920×1536）再由
ffmpeg 统一缩放到目标尺寸。fpv 对基线约 59.7 mm。

脚本同时解析该对的 `datacore_record/*_imu.record`（fpv → `fpv_imu.record`/`fpv-imu`，
手部 → `left_imu.record`/`gripper-left-imu`、`right_imu.record`/`gripper-right-imu`），
写出 `mav0/imu0/data.csv` + `mav0/imu0/sensor.yaml`（`T_BS = T_body_from_imu`），并在
cam0/cam1 `sensor.yaml` 与 `stereo.yaml` 写入卷帘参数 `row_delay`（每图像行秒数，
默认全分辨率 `--rs-row-delay-fullres-us 19.02` 按 `--scale` 换算）和 `time_offset`
（帧时间戳→光学中心偏移，默认 −17.1 ms，可用 `--rs-time-offset-ms` 指定）。

## 4. 带界面运行

```bash
./build/extras/tiger_vslam \
  --calibration /home/tars/hmh/data/vslam/isuit_v3_01350f61_fpv_960/stereo.yaml \
  --left-dir  /home/tars/hmh/data/vslam/isuit_v3_01350f61_fpv_960/left \
  --right-dir /home/tars/hmh/data/vslam/isuit_v3_01350f61_fpv_960/right \
  --timestamps /home/tars/hmh/data/vslam/isuit_v3_01350f61_fpv_960/stereo.csv \
  --image-mode raw --anchor-tracking --stereo-cycle \
  --gui --autoplay --output results/isuit_v3_01350f61_fpv_gui
```

`--image-mode raw` 走原始鱼眼前端，缺省即 `stereo.yaml` 中 `image_mode: raw`；
去掉 `--gui --autoplay` 换 `--no-gui` 即无界面批处理。输出 `trajectory.tum/.csv`
（物理左相机口径）、`progress.*`、`run.json`（`image_processing: raw`、`factor_kind: model_pixel`）
以及各诊断 CSV。

### 4.1 界面同时加载真值（在线 RPE / ATE）

`RuntimeEvaluator` 从 `<dataset>/state_groundtruth_estimate0/data.csv` 读参考轨迹，
所以给 `--gt-tum` 传入动捕真值（`gt_index.csv` 对应的 TUM 文件），脚本会额外生成
`<out>/mav0/`（EuRoC 布局，cam0 的 `T_BS` 取单位阵，机体即物理左相机）：

```bash
python3 scripts/prepare_worldcode_stereo.py \
  --worldcode /home/tars/hmh/data/oss/worldcode_ISuit-V3-01350F61_2026-10-28-15-23-14_0_vlta_reorg_sample_1-0 \
  --out /home/tars/hmh/data/vslam/isuit_v3_01350f61_fpv_960 --pair fpv --scale 0.5 \
  --keep-frames \
  --gt-tum "/home/tars/下载/1028_processing/camera_center_gt_1028/fpv/2026-10-28 15-23-14/mipi-fpv-left-camera.tum.txt"

./build/extras/tiger_vslam --euroc-dir <out>/mav0 \
  --image-mode raw --anchor-tracking --stereo-cycle \
  --gui --autoplay --output results/isuit_v3_01350f61_fpv_online_gt
```

界面右栏的「2s RPE」与「ATE」实时显示，三维视图可用「参考」开关叠加灰色虚线真值轨迹；
结束后 `runtime_evaluation.json` 给出同样口径的汇总（本数据：2s RPE 0.39 cm / 0.36°，
ATE 0.38 cm）。注意 mocap 真值 TUM 的四元数是 `qx qy qz qw`，而 mav0 的
`state_groundtruth_estimate0/data.csv` 要求 `q_RS_w q_RS_x q_RS_y q_RS_z`，脚本负责换序；
顺序错了界面仍能跑，但 RPE 会虚高（曾出现 4.79 cm / 7.95°）。

## 4.2 卷帘快门动态去畸变（`--rolling-shutter`）

ISuit-V3 相机为卷帘快门，快速转动时帧内各行曝光时刻不同。实现与用法见
[`docs/rolling-shutter.md`](../rolling-shutter.md)：`StereoSequence::Read` 用 IMU 陀螺
积分出的相机系角速度对每帧图像做逐行旋转校正（回到主点行参考系的全球快门图），
下游 KLT 跟踪、三角化、BA 与界面自动一致。默认关闭，按设置加 `--rolling-shutter`
启用（要求 `row_delay`、`time_offset`、`imu0/` 元数据齐全，缺失时报错）：

```bash
./build/extras/tiger_vslam --euroc-dir <out>/mav0 \
  --image-mode raw --anchor-tracking --stereo-cycle \
  --rolling-shutter --gui --autoplay --output <run_dir>
```

本数据实测（全分辨率 19.02 µs/行；fpv/lh/rh 的 time_offset 取 −16.0/−12.25/−13.25 ms）：
右手 2 s RPE 平移 2.47→1.39 cm、ATE 3.09→1.82 cm；FPV 平移 0.387→0.331 cm、
ATE 0.395→0.367 cm；左手平均跟踪帧数 292→299（仍会跟丢），平移 RPE 2.76→2.56 cm。
开启后运行目录会写 `rs_summary.json`，记录 τ、时间偏移、IMU 覆盖与各帧最大像素位移统计。

## 5. 本机编译注意

- Ubuntu 24.04 自带 Ceres 2.2 移除了 `ceres::LocalParameterization` 与
  `Problem::SetParameterization`，工程通过 `include/tiger_vslam/ceres_manifold_compat.h`
  在 1.x/2.x 间兼容。
- 系统装有 `/usr/local/lib/cmake/Ceres` 的旧残影时，用
  `-DCeres_DIR=/usr/lib/x86_64-linux-gnu/cmake/Ceres` 指定发行版包。

## 6. 手腕双目（`left-hand` / `right-hand`）实测

同一 worldcode 的手腕双目直接用本框架跑原始鱼眼，会在桌面纹理稀少、手腕快速
移动的片段丢失跟踪（左手第 266 帧、右手第 118–136 帧附近；该段画面几乎全是白
桌面，LK 漂移后 RANSAC 内点不足，ORB 重定位也没有可匹配特征）。手腕相机
（`camera-rtsp-*`）在本框架下只能覆盖序列前段：

| 双目对 | 覆盖 | 2 s RPE (RMSE) | ATE (RMSE) |
| --- | --- | --- | --- |
| 左手 `ll/lr`（0–265 帧） | 8.8 s / 29.3 s | 2.07 cm | 1.97 cm |
| 右手 `rl/rr`（0–124 帧） | 4.1 s / 29.0 s | 5.68 cm | 3.07 cm |
| 左手（500 帧起重启） | 4.5 s | 2.04 cm | 1.44 cm |
| 右手（400 帧起重启） | 4.6 s | 0.76 cm | 0.41 cm |

口径同发版评测（30 Hz 网格、SE(3) Umeyama 不估尺度、2 s RPE）。
需要手腕全程轨迹时，应按设备配置把手腕相机作为刚体组挂到同侧 tracker 相机，
由 FPV/tracker 轨迹经标定外参投影，而不是让手腕双目各自建图。

## 7. 左右手鱼眼 mask

`--pair left-hand|right-hand` 数据准备时默认从 `config/fisheye_masks/ISuit-V3/`
加载对应腕部相机的鱼眼有效区域 mask（遮挡自身夹爪/腕部结构与镜头暗角），写出
`mask0.png`/`mask1.png` 并在 `stereo.yaml` / `mav0` 中引用；前端特征检测、KLT 跟踪、
双目匹配及跨关键帧建点都会避开 mask 外像素。详见 [`docs/fisheye-mask.md`](../fisheye-mask.md)；
`--no-mask` 可关闭。
