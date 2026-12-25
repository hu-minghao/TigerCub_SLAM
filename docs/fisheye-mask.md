# 手腕鱼眼有效区域 mask

ISuit-V3 腕部相机（`camera-rtsp-ll/lr/rl/rr-hand`）为 198°×164° 鱼眼，图像四角是
镜头暗角/无效视场，画面下方可见随相机运动的腕部/夹爪结构。在这些区域提取或跟踪
特征会产生相机系固定像素（错误约束）或无效匹配。
`config/fisheye_masks/ISuit-V3/<channel>.png` 保存每路相机的有效区域 mask
（全分辨率 1920×1536，255=有效像素，0=忽略）。

## 数据准备

`scripts/prepare_worldcode.py` 对 `--pair left-hand|right-hand` 默认加载上述 mask，
按输出分辨率最近邻缩放后写出：

- `<out>/mask0.png`（左目 mask）、`<out>/mask1.png`（右目 mask）
- `stereo.yaml` 中的 `mask0: mask0.png` / `mask1: mask1.png`
- `mav0/mask0.png`、`mav0/mask1.png`（`--euroc-dir` 与 `--monocular` 自动加载）

可用 `--mask-dir DIR` 指定其它目录（按 `<channel>.png` 命名），`--no-mask` 关闭。
FPV 对默认不加 mask（`--pair fpv`）。

## 算法中的使用位置

`StereoSequence::Configure` 加载 mask，随 `StereoImages.left_mask/right_mask`
传入各帧，以下环节将其与原有检测/跟踪区域求交或过滤：

- 新特征/角点检测：`DetectStereoSeedCorners`、`RefillTemporalCandidates`、
  `RedetectDriftedCorners`、`AppendContrastCorners`；
- 帧间 KLT：`RawStereoFrontend::Track`、`StereoFrontend::Track` 丢弃落在 mask 外
  的跟踪结果，`TrackMonoCandidates` 同样过滤；
- 双目匹配/种子三角化：`MatchStereoAndTriangulate` / `MatchStereo` 要求左右目
  匹配像素均在各自 mask 内，否则右目测量置无效（保留单目观测）；
- 跨关键帧建点/关联（`CrossKeyframeTracker`）：缓存逐帧 mask，`Corners`、
  `Propose`/`ProposeOrb`/`ProposeLinks` 与相机 mask 求交，异步建点路径同样传递。

启动日志会输出 `[TigerVSLAM INFO] camera masks loaded: left=yes right=yes`。
实测 mask 对手腕覆盖帮助明显（左手单目视觉第 52→335 帧、左手双目 VISLAM 第
326→637 帧），但也会改变精度与部分路径的跟踪：右手双目 VISLAM 带 mask 时
ATE 4.65 cm，无 mask 时 2.68 cm；左手单目 VISLAM 带 mask 可能更早丢跟踪。
需要对照时用 `--no-mask` 重新准备数据，或移除 mav0 目录中的 `mask0.png`/`mask1.png`。
