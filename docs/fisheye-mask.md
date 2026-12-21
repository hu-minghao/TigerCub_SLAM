# 左右手鱼眼有效区域 mask

ISuit-V3 腕部相机（`camera-rtsp-ll/lr/rl/rr-hand`）为 198°×164° 鱼眼，图像四角是
镜头暗角/无效视场，画面下方还能看到腕部/夹爪自身的固定结构（随相机一起运动）。
在这些区域提取/跟踪特征会产生静态相机系特征（错误约束）或无效匹配。
`config/fisheye_masks/ISuit-V3/<channel>.png` 提供每个相机的鱼眼有效区域 mask
（全分辨率 1920×1536，255=有效像素，0=忽略；来自 SFM 流水线的 ISuit-V3 设备 mask）。

## 数据准备

`scripts/prepare_worldcode_stereo.py` 对 `--pair left-hand|right-hand` 默认加载
上述 mask，按输出分辨率最近邻缩放后写出：

- `<out>/mask0.png`（左目 mask）、`<out>/mask1.png`（右目 mask）
- `stereo.yaml` 中的 `mask0: mask0.png` / `mask1: mask1.png`
- `mav0/mask0.png`、`mav0/mask1.png`（使用 `--euroc-dir` 时自动加载）

可用 `--mask-dir DIR` 指定其它目录（按 `<channel>.png` 命名），`--no-mask` 关闭。
FPV 对默认不加 mask（`--pair fpv`）。

## 算法中的使用位置

`StereoSequence::Configure` 加载 mask 并随 `StereoImages.left_mask/right_mask`
传入各帧，以下环节将其与原有检测/跟踪区域求交或过滤：

- 新特征/角点检测：`DetectStereoSeedCorners`、`RefillTemporalCandidates`、
  `RedetectDriftedCorners`、`AppendContrastCorners`（左右目各自 mask）；
- 帧间 KLT：`RawStereoFrontend::Track` / `StereoFrontend::Track` 丢弃落在 mask 外
  的跟踪结果，`TrackMonoCandidates` 同样过滤；
- 双目匹配/种子三角化：`MatchStereoAndTriangulate` 要求左目在左 mask 内、右目匹配在
  右 mask 内，否则右目测量置无效（保留单目观测）；
- 跨关键帧建点/关联（`CrossKeyframeTracker`）：keyframe 缓存逐帧 mask，`Corners`、
  `Propose`/`ProposeOrb`/`ProposeLinks` 的候选像素 mask 与相机 mask 求交。

启动日志会输出 `[TigerVSLAM INFO] camera masks loaded: left=yes right=yes` 确认 mask
生效。
