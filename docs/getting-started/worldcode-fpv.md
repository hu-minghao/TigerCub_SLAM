# 运行 TARS worldcode 数据（ISuit-V3 双目鱼眼）

本页说明如何把一条 TARS `worldcode_*` 采集数据适配为 TigerCub SLAM 的双目鱼眼输入，并在本机带界面运行。
以 `ISuit-V3-01350F61` 的 FPV 双目为例。

## 1. 数据对应关系

worldcode 的 `datacore_data/` 每路相机都有三档编码：`<channel>.mp4`（原始）、`<channel>_960.mp4`、
`<channel>_480.mp4`，并附 `<channel>_960.json` 逐帧索引（`frame_timestamps_ns`）。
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

输出 `<out>/left|right/*.png`、`stereo.csv`（左侧逐帧时间戳）与 `stereo.yaml`。
fpv 对基线约 59.7 mm；左右帧时间戳偏差 < 0.5 ms，`_960.json` 可直接配对。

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
