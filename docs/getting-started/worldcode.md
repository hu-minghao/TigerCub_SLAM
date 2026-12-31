# 运行 TARS worldcode 数据（ISuit-V3 鱼眼）

本页说明如何把 TARS `worldcode_*` 采集数据适配为 Tiger VSLAM 的单目/双目原始
KB4 鱼眼输入，并在纯视觉和 VISLAM 模式下运行。示例使用 `ISuit-V3-01350F61`
的 2026-10-28 序列，脚本位于 [`scripts/prepare_worldcode.py`](../../scripts/prepare_worldcode.py)。

查看[单目启动、前端耗时与 VINS-Mono 对照](mono-vio-startup.md)，了解首次米制位姿、初始化前看和实时时钟的统计方式。文中路径示例按本机目录组织，请从仓库根目录运行并替换数据路径。

手腕三目可在准备时加 `--trinocular`，回放时加 `--aux-camera 2`。参见[上视跟踪、跨相机匹配与四组对照](../design/isuit-multicamera.md)。此功能限于原始图像的双目多视图 VI 配置。

如需按录制累积相机间旋转并在独立数据上复核，参见[Calib Sentinel 适配](../design/isuit-sentinel.md)。默认沿用原始外参。

如果需要一起标定三路相机到手腕 IMU 的外参、主双目和上视基线，可使用[三目全外参标定工具](../design/isuit-full-rig.md)。可锁定主目到 IMU 的外参及主双目长度，见[逐相机验证与六段动捕实测](../benchmarks/isuit-locked-baseline.md)。按录制标定通过后可用 `--rig-state` 更新工作副本。

需要逐窗检测运动、连续复验和按分量发布时，见[滚动中值、独立尺度检查和分量更新](../design/isuit-rolling-rig.md)。标定入口使用 `--online`，准备新地图并继续标定可使用 `--online-rig-state`。默认关闭。

若主双目基线可信，副目旋转偏差已经影响初始化，可另建状态试用 [`--stereo-recovery`](../design/isuit-stereo-recovery.md)。该模式可在定位尚未启动时标定，只允许更新副目旋转。启用前可先查看[旋转误差扫描与动捕对照](../benchmarks/isuit-stereo-recovery.md)。下载[单文件 HTML 报告](../benchmarks/isuit-stereo-recovery.html)后，在浏览器中打开即可离线切换试验组、查看每段误差和导出 CSV。

## 1. 数据与相机对

worldcode 的 `datacore_data/` 每路相机一般有 `<channel>.mp4`、`<channel>_960.mp4`、
`<channel>_480.mp4` 多档编码，以及 `<channel>[_960].json` 与
`<channel>[_960].index.parquet` 逐帧索引（`frame_timestamps_ns`）。标定分辨率为
1920×1536，`_960` 视频为 960×768，内参按 `--scale` 缩放（默认 0.5）。

可选相机对（`--pair`）：

| 名称 | 左目 `cam0` | 右目 `cam1` | IMU record |
| --- | --- | --- | --- |
| `fpv` | `mipi-fpv-left-camera` | `mipi-fpv-right-camera` | `fpv_imu.record` / `fpv-imu` |
| `left-hand` | `camera-rtsp-ll-hand` | `camera-rtsp-lr-hand` | `left_imu.record` / `gripper-left-imu` |
| `right-hand` | `camera-rtsp-rl-hand` | `camera-rtsp-rr-hand` | `right_imu.record` / `gripper-right-imu` |

FPV 双目基线约 59.7 mm，左手 47.2 mm。手腕相机为 198°×164° 鱼眼，自带 gripper 与
暗角遮挡，适配脚本会默认加载 `config/fisheye_masks/ISuit-V3/<channel>.png`
有效区域 mask（详见 [`docs/fisheye-mask.md`](../fisheye-mask.md)）；`--no-mask` 可关闭。

## 2. 标定与体坐标系

标定通过飞书「标定文件查询接口说明」的接口按 SN + 采集日期查询（脚本内调用
`POST /api/v1/device/resource/file/calib`），也可用 `--calib-yaml FILE` 复用已下载的
官方 `calibData_final.yaml`。SN 与日期从 worldcode 目录名解析，可用 `--sn/--date`
覆盖。离线推荐使用 `--calib-yaml`。在线查询需要在本机安全设置环境变量 `WORLDCODE_CALIB_TOKEN`，也支持现有的 `--internal-token` 参数。不要把凭据写入脚本、Git 或共享日志。

**体坐标系约定与参考仓库不同。** Tiger VSLAM 的 IMU 输入要求 `imu0` 的 `T_BS`
为单位阵，即机体坐标系就是 IMU 坐标系。官方标定把 IMU 挂在左相机下，因此适配脚本：

- 把 `stereo.yaml` 与 `mav0/cam0|cam1/sensor.yaml` 的外参写成 `T_body_from_cam`
  （`body = pair 的 IMU`）；`mav0/imu0/sensor.yaml` 的 `T_BS` 为 16 位单位阵；
- 把动捕真值（`--gt-tum`，默认是左相机中心在 TUM 格式 `t x y z qx qy qz qw` 下的位姿）
  按 `T_RB = T_RC · T_CB` 转换到同一 IMU 机体坐标系，再写入
  `mav0/state_groundtruth_estimate0/data.csv`（`wxyz` 顺序）。

这样 `trajectory.csv`（物理 cam0 口径）、`trajectory_imu.csv`（IMU 机体系）以及
`evaluate_euroc.py` / GUI 的 `RuntimeEvaluator`（把真值经 `cam0 T_BS` 换算到相机）
可以共用同一份真值，不会把外参左臂重复叠加。直接拿参考仓库（cam0 为机体）准备好的
mav0 给本工程使用会因 `imu0 T_BS != I` 被拒绝。

## 3. 生成数据集

```bash
python3 scripts/prepare_worldcode.py \
  --worldcode $HOME/hmh/data/oss/worldcode_ISuit-V3-01350F61_2026-10-28-15-23-14_0_vlta_reorg_sample_1-0 \
  --out $HOME/hmh/data/vslam/tiger_vslam_isuit_v3_01350f61_fpv_960 \
  --pair fpv --scale 0.5 \
  --gt-tum "$HOME/下载/1028_processing/camera_center_gt_1028/fpv/2026-10-28 15-23-14/mipi-fpv-left-camera.tum.txt"
```

手腕数据的真值分别是 `camera_center_gt_1028/ll/.../camera-rtsp-ll-hand.tum.txt`
（`--pair left-hand`）与 `camera_center_gt_1028/rl/.../camera-rtsp-rl-hand.tum.txt`
（`--pair right-hand`）。只用单目时加 `--monocular`，只解码左目并生成仅含 `cam0` 的
`mav0`：

```bash
python3 scripts/prepare_worldcode.py --pair left-hand --monocular \
  --worldcode $HOME/hmh/data/oss/worldcode_ISuit-V3-01350F61_2026-10-28-15-23-14_0_vlta_reorg_sample_1-0 \
  --out $HOME/hmh/data/vslam/tiger_vslam_isuit_v3_01350f61_lh_mono_960 \
  --scale 0.5 --gt-tum "$HOME/下载/1028_processing/camera_center_gt_1028/ll/2026-10-28 15-23-14/camera-rtsp-ll-hand.tum.txt"
```

输出目录：

```
<out>/
├── left/*.png, right/*.png     # --monocular 只有 left
├── stereo.csv                  # 左目逐帧时间戳（timestamp_ns,filename）
├── stereo.yaml                 # 双目文件夹模式标定（raw KB4，含 mask0/mask1；--monocular 不生成）
├── mask0.png, mask1.png        # 手腕 mask（FPV 无）
├── calibration_official.yaml   # 接口下载的官方标定副本（可选保存）
├── frame_pairs.json            # 左右源帧号配对
└── mav0/
    ├── cam0/{sensor.yaml,data.csv,data -> ../../left}
    ├── cam1/{sensor.yaml,data.csv,capture.csv,data -> ../../right}
    ├── imu0/{sensor.yaml,data.csv}
    ├── mask0.png, mask1.png
    └── state_groundtruth_estimate0/{data.csv,sensor.yaml}
```

可选参数：`--max-frames N` 截取前 N 帧；`--keep-frames` 校验 `frame_pairs.json`
后复用已解码帧；`--mask-dir DIR` 指定其它 mask 目录；`--gt-frame body` 表示真值
已是 IMU 机体系。

时间戳与配对：脚本优先读取所选视频对应的 `.index.parquet`（并与同名 `.json`
交叉校验），在 10 ms 容差内按时间戳匹配左右帧，不按流下标直接配对（手部相机常有
1–28 帧的流起始偏移）。IMU 从 `datacore_record/*.record` 解析；FPV 的
`fpv-imu` 原始计数按 16.4 LSB/(deg/s)、4096 LSB/g 转换，手腕 IMU 为 SI 单位。

合并版在 `cam1/capture.csv` 单独保存左、右的实际曝光时刻，单位为 ns。两路 `data.csv` 仍使用左目时刻索引一对图像。输入必须严格递增，时间差不得超过 10 ms，不能把同一右目图像配给多个左目时刻。没有 `capture.csv` 的旧数据按左右同步处理。行校正用右目原始时刻加行延时，并把两路都投到左目光心行时刻。校正使用固定陀螺仪偏置先验，默认零值，在线 VI 独立估计运动中的偏置。

请使用独立的输出目录。已有的 `cam*/data` 实体目录受到保护，不会被脚本替换成链接。改用 `--no-mask` 时须换到没有旧掩码的目录。`--keep-frames` 只适合帧配对和解码规格不变的情况。

### 可选的双目标定检查

若首帧双向光流很充足，输出却报 `Too few stereo landmarks`，先核对是否用对了设备序列号、左右顺序、图像分辨率、相机内参和外参方向。可以使用 NumPy、SciPy、OpenCV Python 和 PyYAML 离线检查 KB4 第一对图像。

```bash
python3 scripts/check_worldcode_stereo.py "$D"
```

其中 `D` 为已生成的双目 `mav0`。脚本不读取位姿或真值。它把图像划成 6 × 4 个区域，一半估计右目旋转残差，另一半验证。左右光心、基线、左目朝向和 IMU 外参定义都保持不变。残差是单位球面极线距离乘右目平均焦距的**近似像素量**。如果第一对曝光角速度达到 0.2 rad/s、时间差超过 2 ms 或 IMU 未覆盖读出区间，脚本会停止。覆盖不足、验证前中位误差不到 1 px、验证后中位误差达到 0.5 px、修正量超过 1.5° 或正深度支持不足均不会通过。

需要在**同一份修正输入**上比较版本时，显式提供全新的输出目录。工具拒绝覆盖已有目录。仅当检查通过时，它才复制元数据，引用原图与 IMU，另存右目标定和 `stereo_check.json`。

```bash
CHECKED="results/rig-check-$(date +%Y%m%d-%H%M%S)/mav0"
python3 scripts/check_worldcode_stereo.py "$D" --output-mav0 "$CHECKED"
# 使用第一帧光心行相对 IMU 的配置偏移，两路的独立偏移保留在各自的 sensor.yaml 中。
OFFSET=$(python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["time_offset"])' "$CHECKED/cam0/sensor.yaml")
./scripts/run_vislam_accuracy.sh --worldcode --imu-offset-s "$OFFSET" "$CHECKED" "${CHECKED%/mav0}/replay"
```

这项诊断适合识别明显的双目不一致。镜头模型、读出时序、重复纹理和近物平移误差都可能投到旋转上，不能把生成的临时外参当作官方标定。记录原输入结果，并在新序列上复验后再考虑重新标定。默认行校正从两路 `sensor.yaml` 读取曝光偏移，`--rs-time-offset-ms` 会覆盖两路数值。VI 的 `--imu-offset-s` 单独设置。

## 4. 运行模式

以下命令均在仓库根目录执行。优先使用 `mav0` 输入（`--image-mode auto` 会根据
`distortion_model: equidistant` 自动选择 `raw`）：

```bash
D=$HOME/hmh/data/vslam/tiger_vslam_isuit_v3_01350f61_fpv_960/mav0
```

### 4.1 双目鱼眼视觉模式

```bash
# 无界面
./build-headless/extras/tiger_vslam --euroc-dir $D \
  --config config/visual.yaml --image-mode auto --stereo-cycle \
  --no-gui --output results/wc_fpv_stereo_visual

# 带界面（把 --no-gui 换成 --gui --autoplay）
./build/extras/tiger_vslam --euroc-dir $D \
  --config config/visual.yaml --image-mode auto --stereo-cycle \
  --gui --autoplay --output results/wc_fpv_stereo_visual_gui
```

也可使用文件夹模式：

```bash
R=$HOME/hmh/data/vslam/tiger_vslam_isuit_v3_01350f61_fpv_960
./build-headless/extras/tiger_vslam --calibration $R/stereo.yaml \
  --left-dir $R/left --right-dir $R/right --timestamps $R/stereo.csv \
  --config config/visual.yaml --no-gui --output results/wc_fpv_stereo_visual_folder
```

### 4.2 单目鱼眼视觉模式

只读取 `cam0`（单目纯视觉轨迹尺度不确定，评测时做 Sim(3) 对齐）：

```bash
./build-headless/extras/tiger_vslam --euroc-dir $D \
  --config config/visual.yaml --image-mode auto --monocular \
  --no-gui --output results/wc_fpv_mono_visual
```

### 4.3 双目鱼眼 VISLAM

推荐直接用精度脚本运行（`--worldcode` 选择 worldcode 鱼眼配置，结束后执行多视图
联合优化；带界面时把 `--offline-imu` 换成 `--gui`）：

```bash
./scripts/run_vislam_accuracy.sh --worldcode --offline-imu $D results/wc_fpv_stereo_vislam
```

等效的展开命令：

```bash
./build-headless/extras/tiger_vslam --euroc-dir $D \
  --config config/vislam-worldcode-fisheye.yaml --image-mode auto \
  --stereo-cycle --features 250 --cv-threads 1 --backend-threads 1 \
  --ba-window 8 --ba-iterations 4 --visual-sigma 0.5 --loop-features 500 \
  --async-loop-keyframe-stride 1 --loop-model auto --history-mode sync \
  --async-loop-max-queue-wait-ms 0 --profile-frontend \
  --record-online-odometry --no-gui --offline-imu \
  --imu --imu-solver multiview --imu-rounds 1 --global-iterations 10 \
  --output results/wc_fpv_stereo_vislam
```

带界面时去掉 `--offline-imu --no-gui`，加 `--gui --autoplay`（同步历史图可改为
`--history-mode async`）。文件夹模式 VISLAM 额外需要 `--imu-root <out>/mav0`。

### 4.4 单目鱼眼 VISLAM

worldcode 的手持/云台运动加速度激励较小，默认单目尺度可观性门限（`required_m` 下限
4 cm、位移残差 3 倍）在 FPV 和手腕序列上不会触发。本工程把这两个门限做成后端配置项：

- `mono_scale_excitation_floor`（米，默认 0.04）
- `mono_scale_residual_factor`（默认 3.0）

[`config/vislam-worldcode-fisheye-mono.yaml`](../../config/vislam-worldcode-fisheye-mono.yaml)
将它们放宽到 0.01 m / 2.0，其余参数与精度配置一致。推荐命令：

```bash
./scripts/run_vislam_accuracy.sh --worldcode --monocular --offline-imu $D results/wc_fpv_mono_vislam
```

等效的展开命令：

```bash
./build-headless/extras/tiger_vslam --euroc-dir $D \
  --config config/vislam-worldcode-fisheye-mono.yaml --image-mode auto \
  --monocular --features 320 --cv-threads 1 --backend-threads 1 \
  --ba-window 8 --ba-iterations 4 --visual-sigma 0.5 --loop-features 500 \
  --async-loop-keyframe-stride 1 --loop-model auto --history-mode sync \
  --async-loop-max-queue-wait-ms 0 --profile-frontend \
  --record-online-odometry --no-gui --offline-imu \
  --imu --imu-solver multiview --imu-rounds 1 --global-iterations 10 \
  --output results/wc_fpv_mono_vislam
```

`mono_alignment.csv` 记录每次尺度/重力拟合的 `candidate_scale`、`residual_m`、
`excitation_m`、`required_m` 与 `scale_observable`。请按 `window` 区分拟合区间。
在固定标定的异步 RS 单目模式中，快速启动每两帧检查一次包含 19 帧的短窗
（`short`）。常规区间（`standard`）就绪时先检查常规解。从启动参考帧起
经过 8 秒仍未完成 VI 对齐时，还会尝试最近约 2 秒且至少 41 帧的区间
（`recent`）。因此同一帧可能有多条记录。同一区间的两次连续估计都应可观，
重力向量之差不超过 0.35 m/s²。短窗的相邻尺度相差不超过 5%，常规及近期区间
不超过 8%。各区间独立确认。若始终不能满足门限，系统保持 `initializing`，并在结束时报告无法建立
米制尺度与重力。评测时同时检查首次 VI 输出时间、覆盖率与可用的 2 秒误差对数。

### 4.5 左手和右手的 RS 相机 VI 回放

以下命令在仓库根目录运行，使用 1 倍速 IMU 回放、异步历史图、4 自由度在线回环和
`multiview` 终局优化。每次只运行一条。去掉 `--gui` 可复现实测的无界面模式，
加 `--check-config` 可检查启动参数。手腕由数据目录决定，单目仅读取 cam0 和 imu0。

```bash
LH=$HOME/hmh/data/vslam/tiger_vslam_isuit_v3_01350f61_lh_960/mav0
RH=$HOME/hmh/data/vslam/tiger_vslam_isuit_v3_01350f61_rh_960/mav0
OUT=results/worldcode_live_01350f61
COMMON=(--worldcode --gui --rolling-shutter --image-rate-hz 20 --track-outliers)
LEFT=(--imu-offset-s -0.01225 --rs-time-offset-ms -12.25)
RIGHT=(--imu-offset-s -0.01325 --rs-time-offset-ms -13.25)

# 左手单目 VI
./scripts/run_vislam_accuracy.sh "${COMMON[@]}" "${LEFT[@]}" --monocular "$LH" "$OUT/lh_mono"
# 左手双目 VI
./scripts/run_vislam_accuracy.sh "${COMMON[@]}" "${LEFT[@]}" "$LH" "$OUT/lh_stereo"
# 右手单目 VI
./scripts/run_vislam_accuracy.sh "${COMMON[@]}" "${RIGHT[@]}" --monocular "$RH" "$OUT/rh_mono"
# 右手双目 VI
./scripts/run_vislam_accuracy.sh "${COMMON[@]}" "${RIGHT[@]}" "$RH" "$OUT/rh_stereo"
```

两个 WorldCode VI 配置均使用 `rolling_shutter: true` 和 `image_rate_hz: 20`。
在读图、预取和跟踪前按相机时间戳选取整对图像，保留原始时间戳、曝光信息和完整 IMU。
30 Hz 输入降至平均 20 Hz 时，保留帧的实际间隔约为 33 和 67 ms，前端仍可能超时。
`image_selection.csv` 可核对所选帧和原序号。低频输入不会插帧。
`--image-rate-hz 0` 可关闭限频，`--offline-imu` 控制回放速度和历史图调度。

这里的两组时间偏移只适用于这次 01350f61 手腕实验。VI 积分用秒，逐行校正用毫秒，
二者都以相机时间加偏移得到 IMU 时钟上的光心行时刻。对不同设备和 FPV 应独立标定。
本例保留原始外参，未打开在线外参估计。回放后可用
`python scripts/check_worldcode_timing.py "$LH" "$OUT/lh_stereo"` 复查偏移方向。
该工具从 `progress.csv` 的相邻短时旋转和原始陀螺仪估计时间差及旋转外参修正量，
不读取真值，不改标定文件。由于视觉位姿可能已经受 IMU 约束，输出只用于排查一致性。
平移外参和行延时需要另外标定。

前端额外过滤默认关闭（`track_outliers: false`）。示例显式开启，便于复现实测。
在时序光流后、位姿求解前，利用历史射线和旋转检测异常轨迹与相对相机固定的点。
这一步只处理已有射线历史的点。剩余支持不足或剔除过多时放弃本次射线预筛选。
用 `--no-track-outliers` 做对照，检查 `tracking_budget.csv` 中的 `track_prefilter_*`。
预过滤复用下节的历史射线缓存，需要同时开启 `track_ray_check` 和陀螺仪旋转。

在滚动快门 VI 的 `raw` 模式中，显式开启 `--track-outliers` 还会在重力对齐后分区补充角点。
该条件按图像模式判断，自动选择 `raw` 的鱼眼和强制指定 `raw` 的针孔相机都会命中。实测范围限于 KB4 鱼眼。
在 IMU 预测可用时，前端检验已有地图点的像素运动，单目检查候选点的极线方向，
双目用当前深度在较早的左目图像中复核。首帧的双目深度仍由实际左右图建立。
`tracking_budget.csv` 在该模式下增记以下统计，定义和实测见[移动前景专项](../benchmarks/worldcode-merge/foreground.md)。

| 字段 | 含义 |
| --- | --- |
| `predicted_flow_rejected` | 有分散地图点支持预测时，排除的明显冲突光流数 |
| `candidate_motion_rejected` | 单目待三角化轨迹中未通过运动方向检查的数量 |
| `map_patch_motion_rejected` | 单目弱跟踪时，最佳相关峰偏离预测中心超过 4 px、未占用局部地图补点名额的次数 |
| `stereo_reference_age_ns` | 双目用来复核新深度的候选左图与当前图的时间差，零表示没有可用参考 |
| `stereo_flow_supported`、`stereo_pose_supported` | 双目在求解前后是否有足够分散且与预测一致的实测点，可跳过部分重复搜索 |

单目 GUI 启动时先显示首帧。搜索初始化图像对期间会预览已经解码的候选图像，
首次提交跟踪结果后切换到带特征的画面。预览不写入轨迹或地图。
VI 按 IMU 时钟回放，显示线程只保留最新的待绘制图像。渲染跟不上时可以跳过
显示帧，估计器仍处理选定的图像。暂停和单步是用户显式控制。

开启前端计时后，`display_timing.csv` 记录跟踪画面的实际首次绘制时刻、排队、
显示数据准备、GUI 等待、绘制和地图采样耗时。初始化预览、重复重绘不计入帧率。
用 `python3 scripts/vislam_runtime_report.py "$OUT/lh_mono"` 查看 `display`
和 `frontend_ms`。比较有无 GUI 时使用同一条数据和同一套参数，依次独立回放。
显示帧率代表特征视图完成绘制的频率，显示器扫描和窗口合成延迟不在统计中。

### 4.6 RS 参数与终局优化

- `prepare_worldcode.py` 将逐行延时和光心行时间偏移写入 `cam*/sensor.yaml`
  和双目 `stereo.yaml`。默认全分辨率行延时为 19.02 µs，按实际图高换算，
  在 960×768 下为 38.04 µs。光心行时间偏移默认为 −17.1 ms。
  可在准备数据时用 `--rs-row-delay-fullres-us`、`--rs-time-offset-ms` 覆盖。
  缺少元数据的旧目录可以复用原准备命令加 `--keep-frames`，也可以回放时加
  `--rs-row-delay-us 38.04 --rs-time-offset-ms -17.1`（适用于上述 960×768 数据）。
- 前端用陀螺仪旋转把图像和掩码校正到光心行的曝光时刻。读出区间 IMU 覆盖不足时，
  左右目一起跳过该帧的校正。`rs_summary.json` 记录输入帧数、覆盖数与估计像素位移。
  逐行校正仅补偿旋转，VI 的时间偏移沿用后端配置。
- 射线外点过滤默认随 RS 开启。可用 `--no-track-ray-check` 关闭过滤，
  或用 `--no-track-ray-imu` 改用视觉旋转。默认角度阈值为 1°，历史窗口为 0.25 s，
  可分别通过 `--track-ray-threshold-deg` 和 `--track-ray-window-s` 修改。
  过滤统计见 `tracking_budget.csv` 的 `track_ray_*` 列。用 `--no-rolling-shutter`
  可关闭逐行校正及其默认开启的过滤。
- `online_odometry.csv` 保存初始化后首次发布的相机位姿，`progress.csv`
  保存运行中的地图快照，`trajectory.csv` 保存最终轨迹。默认终局求解器
  `multiview` 选择部分帧进行多视图 VI 优化，再用 IMU 扩展到各帧；
  实际参与求解的状态数见 `multiview.csv` 的 `states` 列。
- RS 单目终局会尝试从初始化锚点向前查找真实观测。满足 IMU 连续性、几何支持和
  重投影检验的帧可进入独立的短窗口联合优化。固定终局地图及已解算的端点，
  每次最多向前扩展 16 个状态。新恢复的 `mono_backfilled` 记录在
  `startup_recovery.csv`，写入 `trajectory_imu.csv` 与 `inertial_states.csv`。
  原始在线结果及视觉地图不回写。遇到不可靠的观测时可以留下空缺。
- 首轮结束后可运行[独立 IMU 补齐和 VIBA](vislam-completion.md)，处理起始、中间和末尾
  的缺帧。可选全段联合优化会使用实际选中的各帧、重新测量的视觉观测和 IMU。
- 异步 RS 单目在终局 `multiview` 初始化时，用相机运动与 IMU 预积分检查
  首次 VI 对齐之前的视觉轨迹。只有前段尺度膨胀超过三倍、两侧约束充足、
  多个运动区间支持同一尺度且通过重力与残差检查时，才调整这段的初值。
  日志中的 `Multiview VI startup scale` 给出倍率、分界帧和运动一致性。
  后续仍需重投影检查与联合求解。已发布的在线轨迹保持原值。
- 双目全帧联合优化可在数据目录之前加 `--imu-solver sparse`，直接使用各帧及其
  保留下来的视觉观测、地图点和相邻帧 IMU 约束。`--imu-solver staged` 会先做一次
  选帧初始化。全帧求解规模见 `inertial_solver_round_0.txt`。
  `--online-only` 跳过终局 VI 优化。

### 4.7 桌面弱纹理与短时遮挡

图中显示的已跟踪地图点经过匹配、几何验证和关联。画面某处缺少标记时，
应分开检查掩码、角点排序、双向光流、深度与位姿验证。近距离桌面上的平行木纹
可能产生较强的单方向梯度，沿纹理方向的位移仍难以确定。手爪和物体的边缘
还会占用全图角点名额。调低最小距离不会改变角点排序。

- 原始鱼眼 RS 模型中，新点三角化的最小射线距离是 0.1 个地图单位。
  双目范围为 0.1–65 m。单目局部地图沿用初始视觉尺度，VI 对齐后可用
  `vislam.csv` 中同一时刻的 `metric_scale` 将距离换算成米。RS 单目在没有公制
  尺度时保留 65 个视觉单位的上限，以免在初始化阶段引入不稳定的远点。对齐后按
  `clamp(3 m / 每个地图单位的米数, 65, 180)` 确定时序建点的射线距离上限。
  视差、相对深度不确定度、重投影及第三帧验证仍按原来的几何条件检查。
  这些值不控制角点提取。历史图的短时位姿估计 `TrackMetric` 与两帧候选
  `RecentPairs` 会跳过小于 30 cm 的观测。历史图近期补跟检查 18 cm，
  长期重观测建档检查 30 cm。这些检查发生在图像特征提取之后。
- 单目采用陀螺仪引导光流寻找初始帧对时，若补偿旋转后仍有足够视差的轨迹
  不足一半，先保留已验证的解，在后续最多一秒输入中寻找视差覆盖更广的帧对。
  若已验证帧对跨越至少 0.25 秒，视差覆盖足够但三角化点少于 120 个，
  则从第二帧重新提取角点，向前回溯最多 0.30 秒寻找更近的首帧。替代解
  至少需要 120 个三角化点，并通过后续五帧验证。如果帧对间隔至少为 0.18 秒、
  补偿旋转后的视差角至少为 6°、三角化点少于 180 个，且没有找到更近的首帧，
  还可以用第二帧作新起点，在最多一秒内找下一对。此时至少要有 120 个
  三角化点，数量达到原解的约 1.5 倍，并通过同样的五帧验证。找不到时保留原解。
  `monocular_initialization.json` 给出所选帧号、视差和验证后剩余的轨迹数。
- RS 单目实时 VI 在重力对齐后补点时，如果已跟踪观测不足 75 个且空余名额
  至少 24 个，先按 Shi-Tomasi 响应保留约四分之三的名额。其余名额优先分给
  远离已有观测的空白区域，每个 64 × 64 像素网格先选最强的角点。搜索时
  使用 0.0008 的相对质量阈值和 8 像素最小间隔，有缓存时复用已计算的角点响应。
  搜索池可大于最终的候选数，地图点和位姿估计的预算不变。这些像素仍须后续
  光流跟踪和关键帧三角化通过，才能成为可见的地图点。
- 已有投影且首轮光流支持不足时，前端在较细的两层图像金字塔上重试未匹配点，
  快速转腕时还会按旋转预测对齐鱼眼图像，对漏跟点重测，再映回原像素坐标。
  所有补回点仍须满足有效掩码、正反向一致性和位姿验证。单目在位姿不稳时
  可从近期图像中分区补找角点，用两帧三角化，在独立的第三帧验证。
  局部对比度增强只用于这种恢复搜索。如果视觉位姿求解失败或正在短时惯性衔接，
  且原图和增强图的两轮搜索都未恢复跟踪，异步模式还可合并两轮测量重新求解。
  初始阶段没有可用惯性衔接时也能触发。已有视觉解且未在衔接时不做合并。
  同一张图上相距不超过 3 像素的重复测量只计一次。求解仍要求至少 15 个
  通过几何验证且空间覆盖足够的匹配，每个匹配都要有真实的视觉参考帧。
- 在 RS 单目实时 VI 弱跟踪时，等已建点观测估出相对位姿后，还可对稀疏
  网格中首轮未跟住的候选重试局部光流，每帧最多 80 个。0.5 m 只用于
  预测光流搜索起点，不作为建点距离。实际像素须通过双向检查、掩码和
  极线约束。已跟住的像素保持原值，惯性衔接和重定位时不跨帧续接这些候选。
- 对视觉旋转与惯性预测冲突的弱跟踪，优先尝试固定旋转重新估计平移。
  在已对齐的 RS 单目异步 VI 中，若 PnP 保留 40 至 119 个观测，旋转差
  在 (0.003, 0.028] rad 内、平移差大于 1.5 cm，也会用原始光流像素尝试
  此解。至少要有 35 个内点，覆盖原光流和 PnP 观测数各自的 80% 以上，
  同时与惯性预测的平移差降至 1.5 cm 以下且缩小超过三分之一才会采用。
  这些门限只决定是否采用备选解，后续 VI 保留原有观测验证。
  RS 单目实时 VI 在所有参考点距离已知、时序匹配有 24 至 139 个、
  其中远处点不足 26 个时，若近于 30 cm 的点占比达到 60%，会从近期 VI
  图像中查找当前帧的匹配，检查实际像素是否在掩码内。若射线预过滤已
  去掉至少 4 个近点，近点占比达到 50% 即触发同一检查。若能用距离不小于
  30 cm 的观测在至少三个网格内得到至少 15 个内点，才有独立的平移参考。
  原位姿仍能解释其中至少一半内点时保留原解。采用新解时，近处点也参与
  全部像素的复核，不根据距离直接删除已跟踪点。
  只有连续的 IMU 覆盖、有效速度和有限不确定度才允许临时惯性衔接。
  盲推时限从上一次接受的状态起算，新的预测不刷新时限。用 `progress.csv`
  区分 `tracking`、`temporal_recovery`、`imu_supported` 和 `imu_bridge`。
  用 `vislam.csv` 检查 `gate`、`checked_tracks`、`inlier_tracks`、`mature_cells`
  以及 `retry_*`。单次 `visual_rejected` 表示一次联合更新被拒绝。
- 异步 RS 单目 VI 已获得速度且没有进行在线外参估计时，如果 PnP 和 IMU
  预测的旋转相差超过 0.01 rad，且排除单视图、双视图新点后可用点不足 40 个，
  首次求解就更新整个滑窗。这样仍有一次机会在剔除离群观测后重算，
  重试次数、内点要求和 IMU 衔接时限不变。
- 一次弱视觉更新被拒绝后，运动物体上的像素仍可能支持下一帧 PnP。
  若 RS 单目异步 VI 已知参考点距离、IMU 覆盖满足短时衔接要求、PnP 留下
  28 至 49 个观测，且和惯性预测的位移和转角同时相差超过 2 cm 和
  0.01 rad，会再尝试一次三帧匹配。上帧刚通过三帧匹配恢复时跳过这次
  额外搜索。只有通过第三视图复核、重投影与分布
  检查的候选才能改变视觉解。惯性预测只用来引导搜索。
- 异步 RS 单目 VI 用历史图中的同名点复核尺度。通常至少需要 14 个历史状态、
  40 个支持点和三次一致的深度比。快速转腕时初始场景可能在下一次求解前
  离开视野。积累到 12 个状态时，如果支持点至少 160 个，三次估计的极差小于
  0.0175，且中位数的自然对数绝对值至少为 0.07，可提前提出尺度修正。
  仍需通过原有的时效、姿态、偏置和尺度变化检查。`metric_history.csv` 记录提议，
  `vislam.csv` 记录实际应用的 `metric_scale`。

`tracking_budget.csv` 可以逐帧定位观测数减少的环节。按上一帧光心到地图点的
距离统计，近处取小于 30 cm。该分界用于统计和判断观测是否集中在近处。
只在 `range_known` 和
`flow_reference` 相等且非零的帧比较近处与远处，排除单目尺度未确定、使用较早
衔接图像或缺少地图点的帧。相同点在不同帧产生的观测会分别计数。

| 列 | 含义 |
| --- | --- |
| `flow_reference`、`flow_tracked` | 进入光流的参考观测和预过滤前保留的观测 |
| `near_reference`、`near_flow`、`near_after_prefilter` | 同一组近处点在参考帧、光流后和动态预过滤后的数量 |
| `near_tracked` | 最终前端结果中找回的同组近处点，包含补跟，可能多于预过滤后数量 |
| `rotated_flow_added` | 通过旋转对齐额外测得的左目匹配数，后续仍需几何验证 |
| `temporal_corners`、`temporal_forward`、`temporal_triangulated` | 单目恢复搜索的角点、双向光流通过数和可供位姿检验的三角化候选数，含不同对比度的尝试 |
| `temporal_verified` | 有独立第三帧支持并送交局部建图的观测数 |
| `temporal_combined` | 本帧是否由原图和增强图去重合并后重新求解成功 |
| `candidates_before`、`candidates_carried`、`candidates_after` | 待建点候选在跟踪前、跟踪和去重后、重新补点后的数量。最后两列之差是新增候选数 |
| `candidates_recovered` | 局部重试通过的待建点候选数。在去重和外观检查前计数，不能直接加到地图观测数上 |
| `near_dominated`、`history_added`、`background_refit` | 近处观测是否占主导、从近期 VI 图像补回的观测数、是否采用远处观测重估的平移。弱跟踪也可以独立触发历史补跟 |

## 5. 评测

在第 4.5 节变量仍有效的终端中，逐条评测单、双目 VI。需要 NumPy 和 SciPy。

```bash
PY=python3
"$PY" scripts/evaluate_worldcode.py "$LH" "$OUT/lh_mono"
"$PY" scripts/evaluate_worldcode.py "$LH" "$OUT/lh_stereo"
"$PY" scripts/evaluate_worldcode.py "$RH" "$OUT/rh_mono"
"$PY" scripts/evaluate_worldcode.py "$RH" "$OUT/rh_stereo"
```

脚本独立复核所选时间戳。在线使用 `online_poses.csv` 首次发布的 `odom_from_body`，
从 VI 初始化成功开始连续计分。加 `--online-frame map` 可以单独检查同一批首次
发布的 `map_from_body`。终局使用 `trajectory_imu.csv`，单目初始化只计实际
重建的帧。两者各做一次 SE(3) 刚体对齐，保持原有尺度，按原相机时间对照机体真值。
平移 ATE 和 2 秒平移 RPE 均为 RMSE，单位 cm，RPE 配对容差 20 ms。
在线要求单段、两个值均小于 2，终局均小于 1.5。任一精度或完整性条件不满足时
返回非零。耗时单独报告，检查 `frontend` 的吞吐、50 ms 内占比、P95、最大值和
`exposure_timing` 中从计划曝光到发布的延迟。前端统计不包含单目初始化搜索或终局求解。

纯视觉结果仍可用 `scripts/evaluate_euroc.py` 比较相机轨迹，纯单目视觉才用
`--mono` 做 Sim(3) 尺度对齐。下节为旧版本原始帧率记录。

### 5.1 手腕动捕集批量回放

`scripts/run_worldcode_mocap.py` 从 `main_mocap.txt` 读取清单，用 `source_manifest.csv`
匹配来源，按 `dataset.yaml` 和 `gt_index.csv` 定位左手 ll、右手 rl 相机真值。
编号从 1 开始，忽略清单中的注释和空行。缓存布局为 `oss/<worldcode 名称>/`
下的四路手腕视频、时间与曝光元数据、左右 IMU，以及 `calib/YYYYMMDD.yaml`。
每个工作进程仅临时解码当前手腕的图像，用完即可释放。建议单独运行耗时测试。
单独批测 `--modes mono` 时，适配脚本用 `--monocular --paired-timestamps`
读取双目时戳，只解码左目图像，保留与双目批测相同的配对和限频输入。
直接调用适配脚本且仅指定 `--monocular` 时仍使用左目自己的时戳序列。

```bash
PY=python3
SET=$HOME/hmh/tars/sfm_release_eval/datasets/v1.0
CACHE=$HOME/hmh/data/vslam/tiger_vslam_mocap_v1_960/cache_rig2
BATCH=(--dataset "$SET" --cache "$CACHE" --scratch /dev/shm --jobs 1)
DEST=results/worldcode_mocap_local
"$PY" scripts/run_worldcode_mocap.py "${BATCH[@]}" --output "$DEST" --ids 9
```

去掉 `--ids 9` 可回放清单内全部序列。默认无界面，启用第 4.5 节的 20 Hz、RS、
预过滤和终局多视图优化。可用 `--hands lh`、`--modes mono` 限定范围，或指定
`--cases 006_lh_stereo 101_rh_mono` 只复验列出的组合。首次运行会冻结可执行文件、
启动脚本、配置、掩码和缓存中的日期标定文件。同一版本在原目录续跑，
已有结果包括失败记录都会保留。
更换版本或复测失败项时请指定新目录。`--rescore` 使用同目录的日志和保留的真值
重新计算指标，不执行回放。

可以从同一清单直接打开 Qt 实时回放。先按上面的命令设置 `PY`、`SET`、
`CACHE` 和 `BATCH`，再从图形桌面终端运行。以下示例依次显示 009 两只手的单目 VI。

```bash
"$PY" scripts/run_worldcode_mocap.py "${BATCH[@]}" --gui --exit-on-finish \
  --cases 009_lh_mono 009_rh_mono --output "results/live_mono_$(date +%Y%m%d_%H%M%S)"
```

只看一只手时保留对应的一个编号。双目用 `009_lh_stereo`、`009_rh_stereo`。
程序先在临时目录解码该手视频，再打开界面。默认使用 `build/extras/tiger_vslam`，
不加 `--gui` 时使用 `build-headless/extras/tiger_vslam`。可用 `--binary` 覆盖。
去掉 `--exit-on-finish` 可在回放结束后保留窗口。默认包含终局多视图优化，
只看在线结果时加 `--online-only`。每次重新回放应使用新的输出目录。

若另有经过验证的 IMU 标定，可给准备脚本或批测脚本加
`--imu-correction /path/to/profile.yaml`。省略时使用原始 IMU。脚本核对
数据目录和标定中的设备名，批测同时冻结校正文件。下例为恒等变换，左手可独立
设置陀螺仪响应矩阵和加速度计偏置，右手显式保留原值。在传感器坐标系完成单位转换后，
按 `gyro_matrix @ ω` 和 `a - accel_bias` 校正，偏置单位为 m/s²。时间戳、
噪声参数与相机外参保持原值。旧的 `mav0` 目录需要重新准备才会使用新参数。

```yaml
device: ISuit-V3-01350F61
sensors:
  gripper-left-imu:
    gyro_matrix: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    accel_bias: [0, 0, 0]
  gripper-right-imu: {}
```

`metrics.csv` 每行对应一个序列、手腕和模式。先看 `completed` 和 `continuous`。
后者要求一次 VI 初始化、单个惯性里程计段、从初始化至末帧逐帧输出、末帧有视觉
跟踪，且没有丢失、重定位、视觉超时或初始化后的 IMU 缺口。短时惯性衔接仍可保持
里程计连续。`visual_continuous` 额外要求从单目第二个初始帧或双目首帧起，
每一帧都有有效视觉跟踪。用 `first_s`、`online_coverage_pct`、`local_resets`、
`imu_bridge` 和 `last_fused` 补查初始化耗时、窗口重建和末帧融合情况。
精度与前端耗时独立列出。批测程序返回非零表示有跟踪、执行、计分或终局流程异常，
精度是否达线须另看 `online_passed` 和 `final_passed`。并发回放会争用 CPU，
此时的耗时不能代表单实例的实时性能。

## 6. RS 移植前的本机实测（ISuit-V3-01350F61，960×768）

口径：`evaluate_euroc.py`，SE(3) Umeyama 不估尺度（单目 Sim(3)），2 s RPE；
`--offline-imu` 同步历史图；FPV 双目 VISLAM/视觉均跑完全部 889 帧。

| 序列/模式 | 覆盖 | 2 s 平移 RPE | 2 s 旋转 RPE | ATE |
| --- | --- | ---: | ---: | ---: |
| FPV 双目视觉 | 889/889 | 0.381 cm | 0.360° | 0.358 cm |
| FPV 双目 VISLAM | 889/889 | 0.329 cm | 0.364° | 0.295 cm |
| FPV 单目视觉（Sim3） | 755/889 | 0.468 cm | 0.380° | 0.487 cm |
| FPV 单目 VISLAM（Sim3，尺度 1.013） | 780/889 | 0.500 cm | 0.382° | 0.405 cm |
| FPV 双目 VISLAM（`--worldcode --offline-imu` 终局） | 889/889 | 0.355 cm | 0.403° | 0.236 cm |
| FPV 单目 VISLAM（`--worldcode --monocular` 终局，尺度 0.990） | 780/889 | 0.240 cm | 0.376° | 0.157 cm |
| 右手双目 VISLAM（无 mask） | 870/870 | 2.540 cm | 1.449° | 2.676 cm |
| 右手双目 VISLAM（mask） | 870/870 | 2.944 cm | 1.514° | 4.645 cm |
| 左手双目 VISLAM（mask，前段） | 637/881 | 6.481 cm | 3.637° | 7.839 cm |

- 手腕相机在白色桌面/强运动片段会丢失跟踪（与参考仓库现象一致）；mask 对手腕
  序列覆盖有明显帮助：左手单目视觉从第 52 帧失败延长到第 335 帧，左手双目 VISLAM
  从第 326 帧失败延长到第 637 帧。mask 也会改变尺度/精度：右手双目 VISLAM 有 mask
  时 ATE 4.65 cm，无 mask 时 2.68 cm；追求右手精度可用 `--no-mask` 重新准备数据。
  参考仓库默认对 `left-hand`/`right-hand` 启用 mask，本脚本保持一致。
- 单目 VISLAM 的放宽门限仅作用于低激励序列；EuRoC/TUM VI 仍使用默认 0.04 m / 3×。

## 7. 编译注意（Ceres 2.2）

本机 `/usr/lib/x86_64-linux-gnu/cmake/Ceres` 为 Ceres 2.2，移除了
`ceres::LocalParameterization` / `Problem::SetParameterization`。工程通过
[`include/tiger_vslam/ceres_manifold_compat.h`](../../include/tiger_vslam/ceres_manifold_compat.h)
在 1.x/2.x 间切换（含自定义 `InverseDepth`、重力 4DoF `YawParameterization` 的
Manifold 实现）。若 `/usr/local/lib/cmake/Ceres` 存在旧版本残影，配置时指定：

```bash
cmake -S . -B build-headless -DCMAKE_PREFIX_PATH="$PWD/_deps/fbow" \
  -DCeres_DIR=/usr/lib/x86_64-linux-gnu/cmake/Ceres \
  -DVSLAM_ENABLE_QT_GUI=OFF -DVSLAM_ENABLE_LEGACY=OFF \
  -DVSLAM_ENABLE_ROS=OFF -DVSLAM_ENABLE_FBOW=ON -DBUILD_TESTING=OFF
cmake --build build-headless --target tiger_vslam -j8
```
