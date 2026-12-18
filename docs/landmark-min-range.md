# 室内近场最小三角化深度放宽（0.3 m → 0.1 m）

## 1. 背景

原 TigerCub 框架在多个三角化/建图入口硬编码了 `0.3 m` 的最小深度门限
（`RawStereoFrontend::MatchStereoAndTriangulate`、`StereoFrontend::PrepareSeeds`、
`ValidateSeedGeometry`、`TriangulateCrossKeyframe`、`Retriangulate`、
`stereo_direct`、`loop_features`、`mono_initializer` 等）。在手腕相机贴近桌面的
室内作业片段中，桌面/夹具点的真实深度约 0.12–0.25 m，GFTT 角点可以正常提取，
但双目 seed 与跨关键帧建点全部被 0.3 m 门限拒绝，导致观测数衰减后跟踪丢失。
`sensehub-forge` 的 anchor 深度下限为 0.1 m（`anchor_depth_m=(0.1, 10.0)`），
tip 为 0.15 m。

## 2. 改动

- 新增 `include/tiger_vslam/landmark_range.h`：
  `kMinLandmarkRange = 0.1`、`kMaxLandmarkRange = 65.0`（米）；
- 将上述所有 0.3 m 硬编码下限统一替换为 `kMinLandmarkRange`（最大深度统一为
  `kMaxLandmarkRange`，`frame_tracker.cpp` 原上限 60 同步为 65），不改变其他
  重投影、相对 sigma、视差角、噪声门限。
- 涉及 `src/frontend/{frame_tracker,mono_initializer,raw_stereo_frontend,stereo_frontend}.cpp`、
  `src/local_mapping/{cross_keyframe_landmarks,local_mapping_cross_keyframe,local_mapping_lifecycle,stereo_anchor,stereo_keyframe,stereo_triangulation}.cpp`、
  `src/loop/{loop_features,stereo_loop}.cpp`、`src/optimization/stereo_direct.cpp`。

## 3. 动捕房追踪失败率 A/B（24 个 worldcode，默认流程，无 `--rolling-shutter`）

对照：旧二进制（0.3 m） vs 新二进制（0.1 m），同一 worldcode 同一 `--image-mode raw
--anchor-tracking --stereo-cycle` 参数；动捕真值来自 `gt_index.csv` 对应轨迹。
样本为 manifest 的 `[0:12]`（左/右手）与 `[75:87]`（FPV/左/右手），共 24 个
worldcode：FPV 12 组、左手 24 组、右手 24 组。结果在 `/tmp/mocap_ab/results/`。

| 部位 | 旧 0.3 m 完成 | 新 0.1 m 完成 | 说明 |
|---|---|---|---|
| FPV | 12/12 (100%) | 12/12 (100%) | 无变化；两组均完整的 RPE/ATE 0.467/0.412 → 0.476/0.447 cm |
| 左手 | 0/24 (0%) | 4/24 (16.7%) | 失败帧中位 266 → 283；4 条新完整序列 RPE 均值 7.11、ATE 12.18 cm |
| 右手 | 8/24 (33.3%) | 16/24 (66.7%) | 完成率 +33.3 个百分点；失败帧中位 141.5 → 136.5；新完成 8 条（含 17-09-53 精度较差） |
| 合计（左+右） | 8/48 (16.7%) | 20/48 (41.7%) | 失败率 83.3% → 58.3% |

右手两组均完整的 8 条均值：旧 RPE 2.458 / ATE 3.148 cm，新 RPE 2.415 / ATE 3.306 cm；
新完成但旧失败的 8 条中，多数 RPE 2.0–2.6 / ATE 2.0–3.7 cm，个别（17-09-53）RPE 14.0 /
ATE 25.0 cm。左手新完成的 4 条 RPE 5.3–9.0 / ATE 7.5–19.1 cm（旧均未完整，无法同段对比）。

另外单条 15-13-58 / 15-23-14 在开启 `--rolling-shutter` 时：左手旧 0.3 m 分别在
276/288 帧丢失，新 0.1 m 均可完整跑完（897/881 帧），RPE 4.29/4.28 cm、
ATE 5.20/4.05 cm。

## 4. 结论

- 0.1 m 下限显著降低右手追踪失败率（33% 完成 → 67%），左手从 0 条完成提升到 4 条；
  FPV 无误伤；
- 代价是允许近点参与建图后，部分新完整序列精度较低（左/右手各有个别高误差序列），
  两组均完整的对照均值基本持平；后续可考虑 0.15–0.2 m 折中或对近点施加更严格的
  相对深度 sigma/权重约束。
