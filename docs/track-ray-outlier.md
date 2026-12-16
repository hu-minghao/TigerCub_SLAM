# 轨迹射线平滑性外点过滤（track_ray_outliers）

借鉴 `sensehub-forge-algorithm` 的 `pose.initialise.track_outliers`，在 TigerCub SLAM
前端加入按轨迹时间序列的**世界射线平滑性**外点门控：静态路标的世界系观测方向随时间
只有相机平移视差带来的平滑变化，轨迹上出现方向「折角」的观测即为外点（运动物体、
KLT 漂移、左右目误匹配），在进入建图/BA 前将其剔除。

## 1. sensehub-forge `track_outliers` 原理

源码：`/home/tars/hmh/tars/sensehub-forge-algorithm/src/sensehub_forge/pose/initialise.py:119`；
说明页 `docs/track-outliers-explainer.html`。

- **前提**：批量 SFM 初始化阶段只有陀螺样条拟合出的旋转（无平移、无三维点）。每条观测
  用 `R_wc(t) · kb4_unproject(u, v)` 变成世界系单位射线。
- **轨迹定义**：一对 `(camera, landmark)`，按时间排序；同一 landmark 在不同相机上是
  两条独立轨迹。
- **局部预测**：对当前观测 i，取同一轨迹内 `|t − t_i| ≤ window_s = 0.25 s` 的邻居，按
  8 组下标偏移 `(-1,1), (-2,1), (-1,2), (-2,2), (1,2), (-2,-1), (1,3), (-3,-1)`
  组成邻居对 `(a,b)`，在单位射线上做线性插值/外推：
  `s = (t_i − t_a)/(t_b − t_a)`，`pred = normalize(f_a + (f_b − f_a)·s)`，
  残差为 `atan2(|pred × f|, pred·f)` 的夹角（小角度数值稳定）。
- **判决**：取所有有效邻居对预测的**最小**夹角作为残差；`> 1.0°` 判外点，邻居不足 2 个
  或反投影失败的观测也判外点。取 min 的意义：单个坏邻居不会连坐好观测。
- **为什么必须在平移求解之前做**：下一步线性平移解（`cpp/src/init_translation.cpp` 的叉乘
  形式）中场景越小残差越小，外点会把解拉向塌缩尺度，事后无法纠正。
- **与 `camera_fixed` 的分工**：随相机一起动的点（夹爪、衣服）其世界射线是平滑的，能过
  `track_outliers`，需要另一条「相机系几乎不动、世界系大幅摆动」的判据剔除。

### 是否合理

合理之处：

1. **与尺度/深度无关**：只用方向（角度）比较，不需要先知道距离或平移；在只有旋转的
   阶段即可用，正好解决「平移解对初值敏感」的问题。
2. **物理意义清楚**：对静态点 `b_world(t) = normalize(X − c(t))`，相机旋转完全抵消，
   只随相机平移平滑变化；0.25 s 的局部窗内相机运动近似匀速，射线方向在时间上近似
   线性，弦预测误差是二阶小量。
3. **min-over-pairs 稳健**：任一邻居为外点时，其余不含它的邻居对仍给出干净预测；
   相比均值/中位数更不容易误杀好观测。
4. **计算廉价**：纯逐轨迹向量化，无迭代求解。

局限 / 需要注意的地方：

1. **只抓「跳变/折角」**：匀速运动的物体或平滑缓慢漂移的 KLT 轨迹在时间上也近似线性，
   不会被这条判据拦住（仍需外观检查、BA 残差与静态假设兜底）。
2. **线性外推的近似误差**：近距离点 + 高速平移/加速度时，射线方向的二阶曲率可能接近
   1°；`window_s` 与阈值要折中。对 960 宽鱼眼 `fx≈273 px`，1° ≈ 5 px（主点附近）。
3. **邻居不足即删**：离线批量初始化里每条轨迹观测很多，这条保守策略没问题；
   **但在在线 VSLAM 中每帧都会产生新轨迹/种子，照搬会把新点全部删掉**——必须只判
   「可取到 ≥2 个历史邻居」的观测，新轨迹先放行并写入历史。
4. **依赖旋转可靠**：sensehub 用陀螺样条；VSLAM 若用估计位姿算世界射线，滤波器与
   位姿精度耦合，且 BA/回环修正后旧帧位姿会变——需要用最新位姿重新计算历史射线，
   不能直接把旧世界射线缓存下来比较。

## 2. 在 TigerCub SLAM 中的实现

- `include/tiger_vslam/track_ray_outlier.h`、`src/frontend/track_ray_outlier.cpp`
  - 轨迹键：`Observation::binding->track`（Stamp 后跨帧持久的 TrackId）与左右眼
    (`side=0/1`) 组合；历史按 `(track, side)` 保存最近 accepted 样本
    `{frame_id, timestamp_ns, bearing_left_frame}`。
  - 世界射线：用工作相机模型（raw 为 KB4，rectified 为针孔）反投影像素得到相机系单位
    方位，再用帧位姿（world→camera，`frame.pose.rotation`）转世界系：
    - 左：`R_wc(t) · b_left`
    - 右：`R_wc(t) · R_lr · b_right`（`R_lr = rig.rotation()^T`，把右目方位转到左目系）
  - 历史帧位姿从当前 `LocalMapSnapshot::FindFrame(frame_id)` 取，因此局部 BA/回环对历史
    帧位姿的修正会自动反映到历史射线上；仅在 `session` 变化或时间戳回退时清空历史
    （**不**按 `geometry_generation` 清空——手部序列 BA 几乎每帧更新一次）。
  - 因果版判决：只使用历史 accepted 样本（最多 `max_neighbours=4` 个、且在当前
    `window_s=0.25 s` 内），两两组成邻居对做线性外推，取最小夹角；外推比
    `|s| > 4` 的退化对跳过；`threshold_deg=1.0°`。
  - 邻居不足 2 个 → `unassessable`，**保留观测**并写入历史（适配在线跟踪，避免杀死
    新轨迹）。
  - 左目判为外点 → 删除整条观测；右目判为外点而左目正常 → 只清掉右目测量
    （`right = right_y = -1`），保留单目观测。
- 接入点：`src/frontend/frame_tracker.cpp` 的 `FrameTracker::Process`，在最终
  `stamp(frame)` 之后、`describe`/提交之前执行；被删观测不进入当前帧，下一帧也不会被
  KLT 继续跟踪，从而不进入关键帧、三角化与局部 BA。计数写入
  `tracking_budget.csv` 的 `track_ray_checked / track_ray_rejected / track_ray_right_cleared`。
- 配置项（`StereoConfig`）与 CLI（默认开启，与原行为相比仅增加过滤）：
  - `--track-ray-check` / `--no-track-ray-check`
  - `--track-ray-threshold-deg DEG`（默认 1.0）
  - `--track-ray-window-s SEC`（默认 0.25）
  - `--baseline` 会关闭该检查；`run.json` 记录 `track_ray_check/threshold/window`。
- 单元测试：`tests/keyframe_track_ray_outlier_test.cpp` —— 合成静态轨迹中注入 30 px
  （≈3.4°）的射线折角会被删；平滑轨迹通过；新轨迹为 unassessable 并保留；右目射线折角
  只清右目。

## 3. 本数据 A/B 结果

数据仍为 `worldcode_ISuit-V3-01350F61_2026-10-28-15-23-14` 三部位双目（960×768 原始
鱼眼，`--image-mode raw --anchor-tracking --stereo-cycle`），真值评测同发版口径
（30 Hz 网格、SE(3) Umeyama 不估尺度、2 s RPE delta=60 帧）。`off` = `--no-track-ray-check`，
`on` = `--track-ray-check`（默认参数：1.0° / 0.25 s）。

| 部位 | 过滤统计（on） | 指标 | off | on |
| --- | --- | --- | --- | --- |
| FPV（889 帧完成） | checked 116830，rejected 0，right 0 | 2 s RPE 平移 RMSE / 中位 | 0.381 / 0.299 cm | 0.385 / 0.298 cm |
| | | 2 s RPE 旋转 RMSE | 0.362° | 0.367° |
| | | ATE RMSE | 0.372 cm | 0.372 cm |
| 右手（870 帧完成） | checked 59189，rejected 140，right 78 | 2 s RPE 平移 RMSE / 中位 | 2.546 / 1.556 cm | 2.405 / 1.718 cm |
| | | 2 s RPE 旋转 RMSE | 1.200° | 1.374° |
| | | ATE RMSE | 3.126 cm | 3.224 cm |
| 左手（跟踪至跟丢） | checked 24325，rejected 104，right 16 | 跟踪帧数 | 278 | **286** |
| | | 2 s RPE 平移 RMSE / 中位 | 2.359 / 0.788 cm | **2.187** / 0.847 cm |
| | | 2 s RPE 旋转 RMSE | 1.627° | **1.537°** |
| | | ATE RMSE | 2.186 cm | **2.101 cm** |

- 干净慢速的 FPV 上 116830 条判定 0 误杀；手部序列上约 0.24%–0.43% 的观测被判外点。
- 说明：前端的每帧 PnP/Ceres 已带 2.5 px 重投影内点门限与 Huber/时序闭环，大多数外点
  已被逐帧剔除；本过滤器主要作为「跨帧平滑但仍漂移/被误匹配」的补充防线。因此在本数据
  上改动幅度较小：左手（弱纹理、真实外点多）跟踪多撑 8 帧且 RPE/ATE 略好；FPV 无变化；
  右手的变化量与多线程运行间波动同量级（RMSE 略好但中位与 ATE 略差），不能单独视为显著
  提升。
- 阈值敏感性：`--track-ray-threshold-deg 0.5` 时手部拒绝量放大 ~3 倍
  （左手 367 obs/142 right，右手 362 obs/102 right），右手在白桌面段第 137 帧即跟踪
  失败；说明 0.5° 在快速手部运动下过严，默认沿用 sensehub 的 1.0° 更稳妥。

## 4. 已知限制

- 只检测时间序列上的方向折角；匀速运动物体、极慢 KLT 漂移仍需其它检查；
- 依赖当前位姿估计的旋转精度（位姿抖动会进入残差；窗口 0.25 s、阈值 1° 提供余量）；
- 在线因果版本只有过去邻居（sensehub 离线版同时用未来邻居），刚出生/刚恢复的轨迹前
  2 帧不做判定；
- 被删观测会从当前帧丢失，等价于该帧少一个特征（计数可见，阈值可调）。
