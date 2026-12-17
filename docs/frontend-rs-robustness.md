# 前端外点过滤与卷帘快门鲁棒性

本文对照 `sensehub-forge-algorithm` 的前端过滤机制，分析 TigerCub 前端在 RS
（rolling-shutter）相机下的几何门限，并记录由此实施的鲁棒性改动。

## 1. sensehub-forge 前端如何过滤外点

参考源码：`src/sensehub_forge/pose/frontend.py`、`timesync.py`、`pose/initialise.py`。

1. **前端不做帧对 E/F 几何检验**：`track_camera` 仅用金字塔 LK + 前后向一致性
   （`fb_max_px = 0.5`）。注释明确说明快速手腕转动时 RS 弯曲可达数像素，global-shutter
   极线/本质矩阵约束会把成批真实轨迹剔除（F61 左手轨长由 3 帧提升到 22 帧是在去掉该
   检验后）。
2. **相机固定像素掩码**（`timesync.camera_fixed_mask`）：在最高陀螺速度的帧对上做稠密
   Farneback 流，若某像素中位流 < 0.25× 运动中位，则视为跟相机一起动的像素（镜环、
   夹爪、人体/衣服），屏蔽它们，避免其被当作静态特征。
3. **外观漂移截断**（`max_desc_drift = 80`）：ORB 描述子累计变化过大时截断轨迹，处理
   慢漂移。
4. **跨相机关联**（`associate`）：每 3 帧取快照，先按外参 + 陀螺刚体转动补偿，再用
   ORB 描述子在对极曲线（`assoc_epipolar_deg = 0.5°`）上匹配；这里允许旋转补偿后的
   曲线约束，而非 global-shutter 帧对 F/E。
5. **错误轨迹交给 initializer 的 track-consistency 检验**：初始化阶段才建模旋转与 RS，
   用一致轨迹三角化/Bundle，而不是在前端用静态场景几何门限硬删。

结论：RS 场景下前端应优先用 **外观/光流一致性 + 独立的运动（陀螺/RS）模型** 来接纳
帧内畸变，而不是用 global-shutter 的 E/F 矩阵批量剔除观测。

## 2. TigerCub 前端现状

TigerCub 前端（`raw_stereo_frontend.cpp`、`stereo_model_tracking.cpp`、
`stereo_optimizer.cpp`、`cross_keyframe_landmarks.cpp`）**没有使用 F/E 矩阵做外点
过滤**；其几何约束是：

- KLT 正反向阈 0.6 px（`ImageTemporalFlow`）、双目 LK 正反向 0.5 px
  （`MatchStereoAndTriangulate`）；
- raw 鱼眼 PnP：`solvePnPRansac`（1.5 px 当量）+ 常值速度种子 + Ceres Huber 位姿
  细分 + 噪声 Chi-square 内点门限（默认 1 px 噪声、95% 置信度，2 自由度约 2.4 px，
  双目 4 自由度约 2.2 px/眼）；
- 跨关键帧建点（`TriangulateCrossKeyframe`）：相对位姿视线交会 + 2 px 重投影门限
  + 相对深度 sigma ≤ 0.15 + 一秒视差角 + 第三关键帧支撑重投影 2 px。

这些门限都假设 **global shutter** 几何。帧内 RS 动态畸变会让同一帧不同行的真实对应
偏离单一刚体位姿，严格内点门限/重投影门限会在快速转动时成批拒绝真观测。另一方面，
三个纯几何/运动学约束本身并不需要 F/E，只需把 RS 畸变在进入这些门限前消掉，或在
门限失败时留一个受控的宽容回退。

## 3. 本次改动

### 3.1 RS 校正按设置显式启用

- RS 校正保持由 `--rolling-shutter` 显式开启（`StereoConfig::rolling_shutter`
  默认 `false`），也可以通过在 `stereo.yaml` 的 `rolling_shutter` 段配置参数；
  元数据缺失时开启会报错，不静默退化。

显式开启 `--rolling-shutter` 的效果（960 分辨率，`scripts/prepare_worldcode_stereo.py`
写出的元数据）：

| 样本 | 关闭 RS | 开启 RS（`--rolling-shutter`） |
| --- | --- | --- |
| 15-13-58 右手 | 第 142 帧跟丢 | **完整 886 帧**；2 s RPE 1.233 cm、旋转 1.286°、ATE 1.851 cm |
| 15-13-58 左手 | 第 283 帧跟丢 | 第 276–288 帧附近仍跟丢（该段退化为纯旋转+弱纹理，见 §4） |
| 15-23-14 FPV | 2 s RPE 0.331 cm / ATE 0.367 cm（显式 RS） | 0.324 cm / 0.376° / ATE 0.327 cm |
| 15-23-14 右手 | 2 s RPE 2.0–2.3 cm / ATE 2.8–2.9 cm（旧 imu-on） | 1.870 cm / 1.483° / ATE 2.572 cm |

### 3.2 跟踪失败时的 RS 宽容重试（不放弃整帧）

- `StereoFactorFactory::InlierWithScale(pose, obs, point, scale)`：与内点检验相同，但
  将噪声 Chi-square 门限乘以 `scale`；
- `TrackModelPixels`（raw 鱼眼）以及 `StereoOptimizer::Track`（矫正路径）：严格内点
  集合不足 15 → 先用原严格门限的 `RecoverTrackingPose`；仍失败 → 用 `scale = 4`
  （像素门限约 2×，2.4 px → 4.9 px）从常值速度种子/PnP 种子再试一次。仅当严格路径
  已判定本帧丢失时触发，求解仍用 Huber 鲁棒损失与刚性位姿校验，不会放宽 BA/地图
  一致性检验。

### 3.3 慢速/旋转主导段的跨关键帧建点

- `TriangulateCrossKeyframe` 的最小关键帧基线从 `1.0× 双目基线` 放宽到
  `0.25× 双目基线`；第三视图支撑间距和 `IntermediateKeyframe` 的选择随之按实际
  当前跨度缩放（`0.25 × min(span, stereo_baseline)`）。
- 相对深度 sigma ≤ 0.15、视差角 ≥ 1°、2 px 重投影等质量门限保持不变，仍能拒绝
  小基线下的弱几何。

### 3.4 弱纹理特征补充

- 观测数 < 75 的弱跟踪帧上，单目候选轨迹容量由 64 提高到 128（`frame_tracker.cpp`），
  让跨关键帧建点有更多持久轨迹可用；
- 跨关键帧宿主角点检测在强角点 < 24 时以 0.004 质量门限补足弱角点，交由后续几何与
  支撑重投影门限筛选。

## 4. 15-13-58 左手仍跟丢的诊断

该段（帧 266–283）具有典型的退化条件：

- 相机在白桌面上快速转动（~30–60°/s）但平移很小（1–8 mm/帧），关键帧缓存 6 帧内
  基线只有 5–28 mm < 双目基线 47 mm；
- 弱纹理导致左右目立体匹配几乎全失败（`PrepareSeeds` 仅 0–2 个 seed，goodFeatures
  120 角点中左右 LK 通过几何检查的仅 0–3 个）；
- 跟踪观测数从 ~130 衰减到 37；地图中虽有 ~1100 点，但局部地图投影：
  - 3D 投影与当前 KLT 结果偏差几乎都 > 2 px（弱纹理下 LK 漂移），
  - `PatchConsistent` 在低纹理 patch（7×7 std < 4）上被拒绝，
  - 即使补上左目单观测量，候选也只有 1–7 个，低于 `minimum_added=10`；
- 最终帧观测不足导致 PnP/重定位失败。

即该序列的失败主要是 **弱纹理 + 旋转主导导致建图断粮**，而非 RS 畸变或 E/F 过滤；
RS 校正（`--rolling-shutter`）与宽容回退降低了真实 RS 失真场景（如右手 15-13-58）
的跟丢概率，但该退化段仍属已知限制。
