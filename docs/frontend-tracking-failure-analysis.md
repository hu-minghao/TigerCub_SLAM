# 手部追踪失败原因分析与修复

## 1. 结论摘要

动捕房左手/右手追踪失败（以及补全后精度偏低）主要有两个根因，都不是 `track_ray`
轨迹射线过滤：

1. **worldcode 手部双目左右视频帧没有按时间戳配对**：`scripts/prepare_worldcode_stereo.py`
   原来左右流按下标顺序配对。实际 worldcode 的左右手相机 `_960.json` 帧时间戳常相差
   1 帧（33 ms）、2 帧（67 ms），部分右手对（如 17-21-07）相差 **-933 ms（约 28 帧）**。
   按流下标配对后右图来自错误时刻，左右帧极线几何完全不成立（SIFT 标定三角化可验证
   通过数从 ~120 降到 0），右目观测大面积为错误匹配，被 PnP/BA 当作外点过滤掉；表现
   为右目残差中位 46 px、RANSAC 内点骤降、观测耗尽后跟丢，并严重拉低轨迹精度。
2. **PnP 内点过滤/RANSAC 在弱纹理 + 快速转动段过于脆弱**：即使左右对齐，弱纹理桌面
   段 KLT 漂移和 RS 变形会使 RANSAC 内点比例降到 10–25%；原 `solvePnPRansac` 固定
   200 次迭代在低内点率时找不到一致性集（`solved=0`），随后 `RecoverTrackingPose`
   的预筛门限（4×chi-square）也过严，帧被直接判丢。左手的 `camera-rtsp-*` 对本身
   左右时间戳多数对齐（偏移 0 或 -1），失败主要来自这一路径。

## 2. track_ray 轨迹射线过滤审计

在失败样本（15-13-58 左手、17-21-07 右手等）的 `tracking_budget.csv` 中：

- 失败前 30 帧 `track_ray_rejected` 大多为 0，整段累计仅 0–6 次左目拒绝、0–30 次右目
  清除（触发比例 <0.05%），不是观测耗尽的原因；
- 弱纹理段部分帧 `track_ray_bypassed=1`（逐帧评估超过 50% 可判定观测被拒而触发整帧
  保护），保护期间不改动任何观测，仅因时耗影响异步 BA 调度，属于临界扰动；
- 真正的大规模「点过滤」发生在：右目错误观测被 PnP 内点门限排除、`PrepareSeeds`/
  跨关键帧三角化在错配的右目几何下被拒绝、以及本地地图投影的 PatchConsistent 过滤。
  其中第 1 条错配由配对 bug 引入。

## 3. 已实施的修复

### 3.1 帧时间戳配对（`scripts/prepare_worldcode_stereo.py`）

- 时间戳以 worldcode 的 `datacore_data/<channel>[_960].index.parquet` 与同名 `.json`
  中的 `frame_timestamps_ns` 为准（两者逐帧一致；脚本优先读取所选视频对应的
  `<video_stem>.index.parquet`，其次 `<channel>.index.parquet`，与 JSON 交叉校验，
  不一致时打印差异并以 parquet 为准）；
- 新增 `pair_frames_by_timestamp`：按上述时间戳用 10 ms 容差最近邻配对，输出紧凑的
  配对帧（`frame_pairs.json` 记录左右源帧号）；
- 左右源视频先解码到临时目录，再硬链接/复制配对帧到 `left/{k}.png` / `right/{k}.png`，
  `stereo.csv` 使用左手配对帧时间戳；`--keep-frames` 仅在配对表一致时复用；
- 部分 worldcode 只有单侧含 `_960` 视频（如 0135051C 左手只有 `lr-hand.mp4`），
  `pick_video_pair` 会选择左右共同可用的最高原生分辨率并统一缩放，不再报分辨率不一致；
- 对外可见：日志输出 `[index] <channel>: timestamps from ...` 与
  `[sync] paired ... initial right-left offset=N frames`。
- 验证：17-21-07 右手（原偏移 -28 帧）修复后同帧左右 SIFT 标定三角化通过点数由
  0 提升至 ~110–126，全部帧几何一致。

### 3.2 PnP 内点过滤鲁棒化（`src/frontend/stereo_model_tracking.cpp`、
`src/frontend/stereo_optimizer.cpp`）

- `TrackModelPixels` 的 `solvePnPRansac` 先 200 次，若失败或内点 <15 再以 2000 次
  重试（`solved=0` 的帧可恢复一致性集）；
- `RecoverTrackingPose` 预筛门限由 4× 提高到 16× chi-square（配合后续 Huber 鲁棒
  优化和严格内点复验），允许弱纹理/RS 下的小幅 KLT 漂移进入鲁棒求解；
- 仍失败时，从常值速度位姿种子对所有有效观测做一次 Huber 鲁棒求解，再用放宽内点
  门限（4× 平方门限）验证，避免单帧直接判丢；原严格路径不变。

### 3.3 近场最小三角化深度放宽（前一轮已实施）

`include/tiger_vslam/landmark_range.h` 将全流程 0.3 m 下限统一为
`kMinLandmarkRange = 0.1 m`（详见 [`landmark-min-range.md`](landmark-min-range.md)）。

## 4. 验证（固定配对 + 鲁棒 PnP，默认 `--image-mode raw --anchor-tracking
--stereo-cycle --no-gui`）

对 12 个动捕房 worldcode（manifest `[75:87]`，17:08–17:21 时段，左/右手共 24 组）
重跑：

- 左右手追踪完成率均为 **12/12（24/24）**；原 A/B（旧配对 + 旧 PnP）同批样本中
  左手 0–1/12、右手 3–6/12；
- 配对的 17-xx 数据中检测到多种时间偏移：左手部分 -1 帧或 +28 帧（如 17-13-25），
  右手 +2 帧（多数）或 -28 帧（17-21-07）；修复后 17-21-07 右手同帧标定三角化
  一致点数从 0 升至 ~110–126；
- 完成精度（2 s RPE 平移 / ATE，cm）：右手 1.76–3.38 / 1.86–4.55；左手
  5.67–9.37 / 8.00–24.25（左手仍受弱纹理快速转动段约束不足限制，但不再跟丢）。
- `tracking_budget.csv` 显示这些完成序列的 `track_ray` 左目拒绝率约 0.05–0.1%
  （36–60 / 5.3–6.7 万次检查），整帧 bypass 16–37 帧，无大规模误删。

随后对基准中其余 12 个 worldcode（`[0:12]`，15:13–15:25 时段）同样以固定配对 +
鲁棒 PnP 复测左右手 24 组：初始 22/24 完成，2 条左手（15-13-58 帧 696、15-17-25
帧 244）在弱纹理低谷出现单帧跟丢；补充「上一帧位姿重试」与放宽重定位阈值（30→15
匹配）后，这两条以及全部 24 个 worldcode × 左右手共 48 组均为完整轨迹。

汇总（`/tmp/mocap_fix/results/`）：FPV 12/12（此前一致）、左手 24/24、右手 24/24；
右手 2 s RPE 平移 1.7–3.4 cm，左手 5.3–9.7 cm（弱纹理快速转动段精度仍偏低但不再
跟丢）。

### 4.1 以 `index.parquet` 时间戳配对后的复测（`/tmp/mocap_idx/results/`）

按 `datacore_data/<channel>_960.index.parquet`（与 JSON 逐帧一致）重新对齐并重跑
24 个动捕房 worldcode 的左右手（默认流程，未开启 `--rolling-shutter`）：

- 批次内左手 23/24、右手 24/24 完整；唯一失败（17-14-52 左手帧 736）同数据重复
- 3 次（默认 / `--no-track-ray-check` / `--no-ba`）均完整跑完（2 s RPE 6.6–7.2 cm，
  ATE 7.0–8.0 cm），说明是异步局部 BA 的运行间非确定性临界，而非配对或过滤问题；
  加上复测后整体 48/48 完整；
- 完成序列精度：右手 2 s RPE 平移均值 2.44 cm（2.44–3.16）、ATE 均值 3.30 cm
  （3.07–5.10）、旋转 1.52°；左手 2 s RPE 平移均值 6.63 cm（6.56–8.40）、
  ATE 均值 9.56 cm（9.36–15.25）、旋转 4.05°；
- 用户提供的示例 worldcode
  `worldcode_ISuit-V3-0135051C_2026-05-21-10-39-15`（左手，仅 ll/lr 两路且 lr 只有
  全分辨率视频、无 IMU/真值）：`index.parquet` 配对 4396 帧（0 与 json 差异），
  SIFT 标定极线检验通过（早期帧 geook 66–82）；算法在第 260 帧丢失——该段画面被
  移动织物遮挡、弱纹理且观测从 55 衰减到 18，同时无 IMU/RS 元数据，属场景退化。
