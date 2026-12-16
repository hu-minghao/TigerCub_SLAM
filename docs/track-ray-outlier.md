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
  - **整帧保护（bypass）**：在线版使用估计位姿算世界射线，若某帧跟踪位姿暂时变差，
    可能整帧被误判。因此左右目分别统计可判定/被拒数，当任一侧被拒数超过可判定数的
    50%（且可判定数 ≥ 4）时，视为位姿异常而跳过本帧过滤（保留全部观测、不写入历史），
    并计 `frames_bypassed`。
- 接入点：`src/frontend/frame_tracker.cpp` 的 `FrameTracker::Process`，在最终
  `stamp(frame)` 之后、`describe`/提交之前执行；被删观测不进入当前帧，下一帧也不会被
  KLT 继续跟踪，从而不进入关键帧、三角化与局部 BA。计数写入
  `tracking_budget.csv` 的 `track_ray_checked / track_ray_rejected /
  track_ray_right_cleared / track_ray_bypassed`。
- 配置项（`StereoConfig`）与 CLI（默认开启，与原行为相比仅增加过滤）：
  - `--track-ray-check` / `--no-track-ray-check`
  - `--track-ray-threshold-deg DEG`（默认 1.0）
  - `--track-ray-window-s SEC`（默认 0.25）
  - `--baseline` 会关闭该检查；`run.json` 记录 `track_ray_check/threshold/window`。
- 单元测试：`tests/keyframe_track_ray_outlier_test.cpp` —— 合成静态轨迹中注入 30 px
  （≈3.4°）的射线折角会被删；平滑轨迹通过；新轨迹为 unassessable 并保留；右目射线折角
  只清右目；整帧大比例拒绝会被 bypass。

## 3. 多动捕数据 A/B 基准

数据来自 `/home/tars/hmh/data/oss`、`problem_viz`、`oss_01350F61` 下可与
`/home/tars/hmh/tars/sfm_release_eval/datasets/v1.0/gt_index.csv` 对上的 19 个
ISuit-V3-01350F61 动捕 worldcode（mocap_1028 / mocap_1030 两批真值根），共 28 个
worldcode×部位组合：FPV 5、左手 6、右手 17。数据统一按 `--scale 0.5` 生成 960×768
原始鱼眼输入（缺少 `_960.mp4` 的 worldcode 由 ffmpeg 缩放到 960 后输入），运行参数
`--image-mode raw --anchor-tracking --stereo-cycle --no-gui`。评测口径与发版一致
（30 Hz 网格、SE(3) Umeyama 不估尺度、2 s RPE delta=60 帧）。`off` =
`--no-track-ray-check`，`on` = `--track-ray-check`（1.0° / 0.25 s，默认）。

### 3.1 总览

| 部位 | 组合数 | 过滤统计（on 合计） | 结果 |
| --- | --- | --- | --- |
| FPV | 5 | checked 571,550，rejected **0**，right 0，bypass 0 | 5/5 完整完成；on/off 无任何过滤差异 |
| 左手 | 6 | checked 148,713，rejected 71（0.048%），right 88，bypass 16 帧 | 均在中段白桌面跟丢（~250–330 帧），无一完整完成 |
| 右手 | 17 | checked 368,151，rejected 763（0.207%），right 635，bypass 91 帧 | 4 个 on/off 均完整完成；其余多数在弱纹理段早期跟丢 |

FPV 上 57 万次判定 0 拒绝：这组数据干净、运动慢（角速度中位 0.11 rad/s），本过滤器
不触发；其在 FPV 上的 on/off 差异（2 s RPE 平移 RMSE 变化 +0.5%/+1.1%/+7.8%/+0.3%/−1.8%，
ATE 变化 0/+3.5%/+26.0%/+0.5%/−3.8%）就是**同一配置多次运行间的非确定性噪声**，与
过滤器无关（这两组 on/off 均 0 拒绝，理论上应输出相同轨迹；实际差异来自异步局部 BA
完成时刻不同）。

### 3.2 on/off 均完整完成的组合

| worldcode | 部位 | 2 s RPE 平移 RMSE off → on | 变化 | ATE RMSE off → on | 变化 | rejected |
| --- | --- | --- | --- | --- | --- | --- |
| 15-23-14 | 右手 | 2.270 → 2.307 cm | +1.6% | 3.503 → 2.839 cm | −18.9% | 49 |
| 14-26-45 | 右手 | 2.715 → 2.661 cm | −2.0% | 2.997 → 2.788 cm | −7.0% | 55 |
| 14-34-24 | 右手 | 2.054 → 2.184 cm | +6.3% | 2.280 → 3.280 cm | +43.8% | 150 |
| 15-20-52 | 右手 | 2.751 → 2.471 cm | −10.2% | 2.620 → 2.276 cm | −13.1% | 127 |

右手完整组合平均：2 s RPE 平移 −1.1%（2 改善 / 2 退化），ATE +1.2%（中位 −10.0%，
2 改善 / 2 退化）；4 个样本不足以给出统计显著结论，且变化幅度与 3.1 节测得的无过滤
噪声（RPE 最高 ±8%、ATE 最高 ±26%）同量级。

### 3.3 稳定性 / 早期跟丢

- 右手 17 个中，off 完整 7 个、on 完整 4 个；但**关键的是同一配置重复运行本身就
  不确定**：例如 16-09-07 右手 off 首次 930 帧完整、复跑 120 帧跟丢，on 首次 120 帧跟丢、
  复跑 930 帧完整；16-34-40 右手 off 两次都完整，on 一次 144 帧跟丢、一次完整；
  15-13-58 右手 off 两次完整（886 帧）、on 两次在 ~140 帧跟丢（该序列两份 on 的
  tracking_budget 显示 ~140 帧前左目观测本身已从 ~100 衰减到 10–20，过滤器在这个弱段
  仅额外删了少量观测，且第 9 帧尚未发生任何删除时轨迹已出现 1e-4 差异，说明异步 BA
  的时序差异已足以在弱纹理段分岔）。
- 用 `--no-ba`（关闭异步局部 BA）验证：两次相同配置运行的轨迹逐字节一致；FPV 上
  off/on 均 0 拒绝时输出逐字节一致，确认过滤器在无拒绝时零扰动。默认开启 BA 的流水线
  在弱纹理手部序列本身就是混沌/非确定性的（微小数值差异可导致跟丢与否翻转），因此单个
  on/off 对的完成/跟丢差异不能归因于过滤器。

### 3.4 结论

- 在这 19 个动捕 worldcode（28 个部位组合）上，`track_ray_outliers` 过滤器的实际触发率
  很低：FPV 0 拒绝，左手 0.05%，右手 0.2% 的观测被拒、极少数帧被 bypass；
- 完整序列上的精度变化量（±2%–10% 级）与流水线运行间非确定性噪声同量级，**未观测到
  稳定、可归因于该过滤器的精度或稳定性增益**；仅在弱纹理手部序列可能因微扰改变个别
  序列的跟丢时刻（可好可坏）；
- 阈值敏感性仍如前：`--track-ray-threshold-deg 0.5` 量级过严（手部拒绝量约 3 倍，
  右手第 137 帧即跟丢），默认 1.0° 与 sensehub 一致；
- 若后续希望得到确定性可比的结论，应在 `--no-ba` 或同步 BA 配置下成对评估，并做多次
  重复取均值。

## 4. 已知限制

- 只检测时间序列上的方向折角；匀速运动物体、极慢 KLT 漂移仍需其它检查；
- 依赖当前位姿估计的旋转精度（位姿抖动会进入残差；窗口 0.25 s、阈值 1° 提供余量；
  整帧大比例拒绝时 bypass 以防误杀）；
- 在 TigerCub SLAM 现有逐帧 PnP/Huber 内点门限下大多数外点已被拦截，该过滤器的边际
  贡献有限；
- 在线因果版本只有过去邻居（sensehub 离线版同时用未来邻居），刚出生/刚恢复的轨迹前
  2 帧不做判定；
- 被删观测会从当前帧丢失，等价于该帧少一个特征（计数可见，阈值可调）。
