# 在 Tiger 中累积 Calib Sentinel 相机间旋转估计

建议先保留固定外参运行 VIO，同时在每次 WorldCode 录制结束后更新一个独立的标定状态。一次录制最多贡献一次旋转观测。只有多次估计稳定、同一个均值又通过后续图像验证，才允许显式选择该候选用于下一段实验。**默认不应用任何候选。** 此处的在线更新以录制结束为触发点，当前实现需要采集程序或回放脚本调用，不在跟踪线程逐帧求解，也不改动活动地图。

[实测结果与局限](../benchmarks/isuit-sentinel.md) · [三目定位流程](isuit-multicamera.md) · [状态更新脚本](../../scripts/sentinel_consensus.py) · [准备数据](../../scripts/prepare_worldcode.py)

完整三目方案另见[联合求解每只手的 18 个空间外参变量](isuit-full-rig.md)。该方案另用独立的状态文件。

## 一次标定测量了什么

本地对照为 `calib_sentinel` 的 `40ed9e9`，以下路径相对于该工程。直接调用其实现，避免复制一份有差异的投票方式。

1. `camera_calibration/holdout.py`（位于 `calib_sentinel/` 包内）用陀螺数据筛选低运动图像对，再做掩膜过滤、双目 SIFT 匹配和鱼眼反投影。每对对应点给出两条单位视线。当前输入为 `_960`，使用 `rs-mid` 和中心时间戳。
2. `camera_calibration/direct.py` 对右目到左目变换 `p0 = R p1 + t` 最小化归一化的对称角误差。分子为 `b0ᵀ [t/‖t‖]× R b1`，以球面切向导数归一化，使用 Cauchy 损失。分别拟合旋转、平移方向和联合五自由度，并检查拟合帧前后半段是否一致。基线长度在这条极线约束中不可观。
3. `camera_calibration/shared.py` 与 `selection.py` 在同一批留出匹配上比较原参数和候选。只有 `CANDIDATE`、显式 `update_rotation`、单独旋转证据 `eligible` 且三个留出窗至少两个支持，才读取 `selection.updates.Rotation`。单独方向投票、否决结果、联合诊断值不能代替旋转观测。
4. 默认的 `shared` 方案还用主目运动、IMU 和共享三维点估计米制基线，并有物理范围、可观性和独立验证限制。当前新增的原始数据入口选 `direct`。已有的 `shared` 报告也可读，仍只取通过单独验收的旋转。未引入基线、平移方向或 IMU 更新。

## 多次测量怎样融合

每台设备、每只手的有向相机对和每版原标定分别存状态。左手为 `lr → ll`，右手为 `rr → rl`。估计是相机对的**绝对旋转**。每次都从同一份离线标定出发，不把各次修正量累加。相同录制、时间重叠、时序倒置、设备或参考位姿不符会报错。状态保留最近 24 次采集决策以及最近两次独立验证，每份状态只由一个写入者按时间更新。

把小角度误差视为近似高斯，有助于估计均值的精度。大量相邻帧往往共用特征、运动和系统误差，因此每段等权。先找与其他旋转的角距离之和最小的样本，再以到该样本的角距离计算中位数和 MAD。剔除距离大于 `clip(中位数 + 3 × 1.4826 × MAD, 0.05°, 0.30°)` 的样本。对保留的旋转迭代计算 SO(3) 均值，四元数取正号或负号不影响结果。

```text
eᵢ = Log(R̄ᵀ Rᵢ)
R̄ ← R̄ Exp(mean(eᵢ))
Σ = cov(Log(R̄ᵀ Rᵢ))
报告的局部变化 = Log(R原ᵀ R̄)
```

角度报告采用度，协方差单位为度²。最大主轴标准差 `s = √λmax(Σ)` 反映单次估计的散布。`s/√n` 是以独立同分布为前提的名义标准误。相同场景、镜头内参、时序模型和择优筛选都会引入相关性或偏差。这个数不等于实际外参误差，不能据此宣布标定正确。

| 环节 | 首版工程阈值和动作 |
|---|---|
| 收集 | 自动模式至少累计 12 段决策。至少 5 个内点，并覆盖通过单次旋转验收样本的 60% |
| 一致性 | 最大主轴标准差 ≤ 0.18°，名义标准误 ≤ 0.07°，按时间前后两半的均值差 ≤ 0.15°，总改变量 ≤ 1° |
| 独立验证 | 冻结均值。接下来两段各用三个真实留出窗调用 Sentinel 的 `compare_windows` 和 `choose`。两段都要通过，不重新拟合 |
| 持续观察 | 成功后继续验证冻结值。最近两次不能全部通过时撤销几何通过状态，下一次回到收集。只要加入新的拟合样本，旧验证即失效 |
| 应用 | 准备后续录制时显式传入状态。重新检查身份、时间、原外参、重新求出的均值及实际验证过的四元数。未通过保持原值，状态不一致则中止 |

这些阈值是本次原型的选择，尚未在多台设备上确定误报率。原生投票还检查残差数量、覆盖、方向符号和模型支持。通常要求中位角误差至少改善 5% 且 P90 不增大，另有符号反转判定。每段合并后的中位数和 P90 均不得劣化。`geometry_validated` 只表示几何证据通过。上线前还应按设备、手腕和运动类型，用独立的米制参考对照轨迹误差、尺度偏差和跟踪连续性。

## 如何使用

在 Tiger 源码根目录运行。Python 环境需具备 Tiger 数据转换依赖和 Sentinel 相机标定依赖，包括 NumPy、SciPy、OpenCV 和 rosbags。原始输入模式读取本地标定和视频。`SENTINEL` 指向包含 `calib_sentinel/` 包的工程根目录，`CALIB` 指向原始设备 YAML，`OUT` 为独立输出目录。

每结束一次完整录制，按顺序执行下面的命令，`WC` 每次换成新录制的目录。也可以在 `--step` 后依次传入多个目录。左右手必须使用不同状态文件。右手改为 `--group right` 和 `right.json`。

```bash
python3 scripts/sentinel_consensus.py --sentinel-root "$SENTINEL" \
  --state "$OUT/left.json" --group left --work "$OUT/runs" \
  --calib-yaml "$CALIB" --step "$WC"
```

已完成 Sentinel 计算时，可以将 `--step` 后的目录换成按时间排序的单相机对 `result.json` 文件。例如双手任务中的 `left/result.json`。保留同目录的 `device.json`。后续验证还需对应的 `prepared.json`、`raw-mask.png`、`raw-mask-right.png` 和三个 `holdout-0N.bag`。只完成准备的 `PREPARED` 记录仅可用于验证。手动分组实验可用 `--collect` 和 `--validate` 代替 `--step`，前者允许显式指定收集段数，内点、一致性和两次验证要求不变。

在未来录制的独立工作目录上做对照。`NEXT` 必须晚于状态中用过的所有窗口。`GT` 是该录制的主目动捕轨迹，仅评分时需要。没有动捕时省略 `--gt-tum`，按[普通三目流程](isuit-multicamera.md)运行定位。

```bash
python3 scripts/prepare_worldcode.py --worldcode "$NEXT" \
  --calib-yaml "$CALIB" --pair left-hand --trinocular --scale 0.5 \
  --sentinel-state "$OUT/left.json" --gt-tum "$GT" \
  --temporary-frames --keep-frames --out "$OUT/trial"
python3 scripts/run_auxiliary_ablation.py "$OUT/trial/mav0" "$OUT/replay" \
  --binary "$TIGER_VSLAM_BIN" --modes combined --offset-ms -12.25 \
  --rig-rotation-sigma-deg 0
```

示例时偏仅用于本次左手数据。对照组去掉 `--sentinel-state`，使用另一个输出目录。候选只替换工作副本中 `cam1` 相对于 `cam0` 的旋转，按 YAML 的 `wxyz` 顺序写入，保持光心、基线、主目、上视相机和 IMU 不变。输出目录的 `sentinel_applied.json` 记录 `ROTATION_ONLY` 或 `KEEP_OFFLINE` 以及当时的状态。关闭图内相机微调，以免同一外参受到两种更新。

## 扩展到多相机

当前 Sentinel 的手腕输入只给主双目提供完整验证。上视相机 `lu/ru` 仍参加 Tiger 三目跟踪和联合优化，其外参保留原值。扩大支持时先给有足够共视的每条边定义同步、掩膜和独立验证。对同一刚体固定一个参考相机，估计每个镜头相对于它的唯一旋转，并用冗余边检查环路一致性。约 90° 的上视镜头可能需要跨时刻共视点和运动激励。无有效支撑时继续固定。多个刚体的状态不得混合。纯视觉模式可复用旋转融合和验证，恢复绝对长度仍需已知基线或独立米制观测。
