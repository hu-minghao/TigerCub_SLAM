# iSuit 三目外参的旧版分批验证策略

新建在线标定默认使用[持续收集、滚动中值和分量更新](isuit-rolling-rig.md)。以下说明 `--online-method batch` 的 v1 行为，适用于已有分批状态及复现实验。

[逐窗回放和独立动捕验证](../benchmarks/isuit-online-rig.md) · [全外参求解与坐标约定](isuit-full-rig.md) · [三目定位](isuit-multicamera.md)

功能默认关闭。每只手单独运行一个标定器，按时间接收同步图像和 IMU。每当获得一个合适的短窗口就联合估计三条外参。一个分量稳定后，在后续新数据中单独与当前值比较。连续通过才发布下一版。未通过时始终保留最近一次已接受的参数，初始值来自设备 YAML。

## 开启和使用

在 Tiger 工程根目录运行。使用能导入 `calib_sentinel` 及其依赖的 Python，`SENTINEL` 指向含 `calib_sentinel/` 的源码仓库，本次验证版本为 `40ed9e9`。`CALIB` 是原始设备标定，`WC` 是含三路 960 × 768 视频、索引和本手 IMU 的 WorldCode。以下时间偏移只针对本轮设备。右手使用独立状态、`right-hand` 和 −13.25 ms。原分辨率每行默认 19.02 µs。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENCV_OPENCL_RUNTIME=disabled
python3 scripts/rig_calibration.py --online --online-method batch \
  --sentinel-root "$SENTINEL" --calib-yaml "$CALIB" \
  --state "$OUT/left.json" --pair left-hand --offset-ms -12.25 \
  --update-components 1.rotation --step "$WC"
```

`--step` 可按时间传入多个目录。每个窗口处理完毕后原子保存一次，标准输出含 `[online-rig]` 前缀的逐窗 JSON。中断后可从最后一个目录重新启动，自动略过已提交的历史窗口。旧版按完整录制投票的入口继续保留。两种状态文件分开存储。

| 选项 | 行为 |
|---|---|
| `--update-components 1.rotation` | 开启后的默认选项，仅允许副目相对主目的旋转更新 |
| `--update-components none` | 完成全部拟合和验证，记录 `monitor_pass`，不发布更新 |
| `--update-components rotation` | 两台非主目均允许更新旋转 |
| `--update-components 1.rotation,2.rotation,2.direction,2.length` | 保留主双目的离线方向和长度，允许上视三类分量独立更新 |
| `--update-components rotation,direction,length` | 两条相机边的六个分量都允许参与验收 |
| `--fit-windows 8 --wins 3 --gain-pct 5` | 拟合窗数、连续通过次数、每次最低代价降幅百分比。取值分别为 6 至 48、2 至 12、开区间 (0, 100) |

`1` 是副目，`2` 是上视。`T_I0` 为主目到 IMU，`T_01`、`T_02` 分别将副目、上视坐标变换到主目。三条外参全部参与估计，`T_I0` 仅用于诊断和消除参数相关性，发布时保持原值。旧版的 `--lock-primary`、`--lock-main-baseline` 及整组验收开关只适用于按录制标定。这里的选择只影响哪些分量可进入独立验证和更新。

### 新地图自动接收版本

下列命令在准备当前录制前读取该手状态，并在本次输入固定后逐窗推进标定。不存在状态文件时从原外参开始。每次准备新的录制都可沿用同一个状态。若已用上面的命令处理过 `WC`，此处选择严格更晚的 `NEXT`。

```bash
python3 scripts/prepare_worldcode.py --worldcode "$NEXT" --out "$OUT/next" \
  --trinocular --pair left-hand --scale 0.5 --calib-yaml "$CALIB" \
  --rs-time-offset-ms -12.25 --sentinel-root "$SENTINEL" \
  --online-rig-state "$OUT/left.json" --online-method batch --update-components 1.rotation \
  --temporary-frames --keep-frames
```

只想用已有版本时，将 `--sentinel-root`、`--online-rig-state` 和 `--update-components` 换成 `--rig-state "$OUT/left.json"`。当前地图使用的快照保存在输出目录的 `rig_applied.json`，标记为 `ONLINE_RIG` 或 `KEEP_OFFLINE`。`stream` 状态在本次处理后可以领先于地图快照。读取旧状态会校验设备、左右手、相机、内参、噪声、离线参考、时间参数、版本、拟合证据及连续验收记录。续跑时保持相同策略，策略或设备变化时使用独立文件。每个文件仅允许一个写入者。

在 Tiger 定位时按三目流程开启 `--aux-camera 2 --aux-mode combined`。当前 C++ 管线使用不可变几何，并在跟踪、三角化、关键帧和地图中缓存标定。标定器立即发布新快照并在下一窗以它为基准。Tiger 在新建地图时采用已发布版本，不改写活动地图、已有轨迹或原始标定文件。部署端可在创建新跟踪会话前读取 `snapshot()`。若需要恢复原始标定，新地图准备时去掉状态参数，时间参数保持一致。

## 逐帧接入

[实时入口](../../scripts/online_rig.py)与录制回放使用同一个 `OnlineRig.process`。以下示例放在可导入 `scripts/` 目录下模块的程序中。`source` 每次提供一个已同步的三目帧及上一次调用以来的 IMU 样本。第一批 IMU 需覆盖第一帧在 IMU 时钟下的主点行时刻，之后提供至本次采集时刻的数据。时间戳均为有符号整型纳秒，图像依次为主目、副目、上视的 960 × 768 灰度 uint8，角速度和加速度分别为 N × 3 数组，单位为 rad/s 和 m/s²。

```python
from pathlib import Path
import yaml
from online_rig import LiveRig, open_stream, policy
from rig_observations import reference

identity = reference(yaml.safe_load(Path(calib_yaml).read_text()), "left-hand")
engine = open_stream(identity, -12.25, 19.02, sentinel_root, state_path,
                     policy("1.rotation,2.rotation,2.direction"))
worker = LiveRig(engine)
pending = []
try:
    for stamps_ns, gray_images, imu_ns, gyro, accel in source:
        job = worker.push(stamps_ns, gray_images, imu_ns, gyro, accel)
        if job is not None:
            pending.append(job)
        while pending and pending[0].done():
            event = pending.pop(0).result()
            if event["action"] == "update":
                version, transforms = engine.snapshot()
                print(version, event["component"], transforms)
finally:
    worker.close()
    for job in pending:
        print(job.result())
```

`push` 假定同步输入为 30 Hz，每两帧取一帧，收齐 38 帧即提交后台处理。图像在选中时复制。已有 15 Hz 闭合窗口的上游也可以调用 `submit`，输入 N × 3 图像时间戳、按相机排列的三组图像、刚好包住窗口的 IMU 数据。`submit` 在任务完成前借用输入内存。队列最多有一个执行任务和一个待执行任务，过载时丢弃新窗口并增加 `worker.dropped`，下一次验证重新计数。调用者需读取 Future 以处理异常。无损复算使用同步 `process` 或命令行。回放速度不等同于在线吞吐。

## 估计与决策细节

1. **运动初筛**。[检测代码](../../scripts/rig_gates.py)使用去均值角速度协方差的迹平方根和两个较小特征值之和的平方根。前者至少 0.35 rad/s，后者至少 0.15 rad/s。加速度模长的第 90 与第 10 百分位之差至少 0.7 m/s²。模长能减弱纯转动时重力方向变化的影响。角速度峰值超过 6 rad/s 或加速度峰值超过 40 m/s² 则跳过。屏蔽激励不足或明显冲击后再进行光流。
2. **同步和图像检查**。原始三目时差不超过 3 ms，最大图像间隔 105 ms、IMU 间隔 12 ms，IMU 覆盖整窗。每路至少 120 个有效观测、30 条至少 4 帧的轨迹、覆盖至少 60% 的帧。单位视线前两维的最小主轴标准差至少 0.12。检查副目与主目的同帧轨迹 ID，拒绝重复、非法或非有限观测。主副目共享地标，上视经时间跟踪和共同的 IMU 轨迹参与联合优化。
3. **完整拟合**。每个通过初筛的窗口调用[三目求解器](../../scripts/rig_window.py)，联合优化 18 个外参自由度、运动、零偏、重力和地标。初始化检查时序视差、三角化和惯性支持。轨迹位置标准差范数小于 3 cm、加计零偏大于 0.6 m/s²、陀螺零偏大于 0.05 rad/s、未收敛或信息异常则剔除。消去局部变量后，将同一当前版本下的无先验信息矩阵和右端项做 Huber 稳健合并，合并时只加一次正则。窗口互不重叠，允许跨录制收集。
4. **逐分量稳定性**。[分量判据](../../scripts/rig_components.py)先检查数据项满秩。用完整信息矩阵的逆求边缘协方差。沿单位基线投影得到长度不确定度，在切平面投影得到方向不确定度。方向变化用当前半径乘夹角表示，单位 mm。每个分量至少三分之二的单窗解支持同一改动方向，改变量大于两倍最大标准差，前后半组差小于改变量，还要符合下表。长度额外检查 Sentinel 的手部物理范围，副目 45 mm ±15%，上视 34.22 mm ±25%。
5. **冻结与独立验收**。无合格候选则滚动拟合。冻结后，后续窗口仍做完整估计以筛查几何质量，估计结果不再加入本轮候选。以同一批观测和初值分别固定当前外参与各个单项试验外参，重新优化位姿、速度、重力、零偏和地标。代价包含三目鲁棒视线误差、IMU 预积分和重力模长项。总降幅至少 5%，且每个相机和 IMU 代价均不得恶化超过 5%。不合格窗口、丢窗、间隔超过 5 秒或某项验证失败会打断相应连续计数。默认验证最多 9 窗，等于所需连续次数的三倍。自首个拟合窗起超过 120 秒清理过期证据。
6. **原子发布**。连续 3 次成功后，只提交通过检验的一项。若同时有多项通过，比较它们连续几次中最小的改善幅度，取较大者。单改旋转时平移不动，单改方向时保持当前长度，单改长度时保持当前单位方向。版本加一并清空本轮拟合和验收证据。下一轮从新几何重新线性化，从而避免把旧版本的成功次数沿用到新版本。验收历史保留在 `updates` 中，供重启和应用时重新核对。

| 分量 | 最大标准差 | 最大半组差 | 最大单次改动 | 相对离线累计偏移上限 |
|---|---:|---:|---:|---:|
| 旋转 | 0.12° | 0.15° | 0.8° | 1° |
| 方向弧长 | 0.8 mm | 1.25 mm | 3.5 mm | 5 mm |
| 长度 | 0.6 mm | 0.75 mm | 2 mm | 3 mm |

这些数值是本轮工程初值。相邻窗口可能具有相关的系统偏差，局部协方差也不包含全部模型误差。VI 代价下降无法单独证明外部米制尺度更准确。建议先用 `none` 观察新设备，再依靠独立参考数据决定允许更新的分量。
