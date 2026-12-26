# 首轮 VI 后独立补齐轨迹

先完成一次[WorldCode VI 回放](worldcode.md)。工具从磁盘读取结果，只写入新的目录。
在线回放、可视化和实时性统计均不依赖此工具。原始轨迹、补齐结果、联合优化结果
可以分别评分。

从仓库根目录运行。下文的 `full_v2`、`full_v3_mono`、`full_v4` 是已归档的不同首轮批次。复现时请替换为自己的 `run_worldcode_mocap.py --output` 目录及对应的案例编号。

## 自动恢复首轮失败

执行下面的命令就可以在已有首轮结果上单独运行，不需要重新启动 VI 或可视化。
这里选用一条首发后跟丢的单目记录。示例将单端积分上限从默认的 5 秒提高到
25 秒，以容纳较长的缺口。纯惯性结果在这种情况下可能产生米级漂移。

```bash
PY=python3
B="$PWD/results/worldcode_mocap_v1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DEST=$(mktemp -d "$B/recover_XXXXXXXX")
"$PY" scripts/run_worldcode_completion.py "$B/full_v3_mono" "$DEST" \
    --cases 007_rh_mono --recover --max-extrapolation-s 25 --evaluate
"$PY" scripts/report_worldcode_completion.py "$DEST"
```

`--recover` 自动启用 VIBA。可以在单条工具和批量工具中使用，不需要指定手工求解选项。
初始选择只依据首轮文件中的有效位姿和选帧数量。求解和重试均不读真值。

| 首轮保存的状态 | 自动选择 | 坐标系 |
| --- | --- | --- |
| 有有效终局位姿 | 仅补缺口并在附近做 VIBA，无缺口则跳过求解 | 首轮 |
| 无终局，首发覆盖至少四分之一选帧 | 全段 VIBA、复访，若尾段丢失则在有足够历史时释放最后 1.5 秒位姿先验 | 首轮 |
| 无终局，首发存在但不足四分之一 | 从初始公制位姿重新估计运动，做全段 VIBA 和复访 | 保留首发参考位置 |
| 没有有效公制位姿 | 尝试局部重建，要求 IMU 连续且有足够运动与图像观测 | **新局部原点和航向** |

四分之一是短片段的经验分界。它使用首轮选帧数，切换到原相机时间轴时保持不变。
如果有首发锚点的全段优化全部被拒绝，且拒绝原因是锚点冲突、三维结构或视觉支持
不足，自动模式会用原始 IMU 补齐结果和光流重新初始化一次，保留首发参考位置。
重试沿用相同的验收条件。已有通过的窗口、没有像素观测、已经重新初始化或手工
指定模式时不再重试。首次拒绝详情保存在 `recovery.rejected_viba`，末次求解结果
见 `viba`。批量表中的 `recovery_retry` 和 `rejected_reasons` 记录这一步。
`runtime_s.viba` 为累计时间，已包含 `runtime_s.rejected_viba`。
查看 `report.json` 中的 `recovery`、`input.world_frame` 和 `viba.status` 复核实际执行路径。
批量指标也记录 `recovery_reason` 和 `world_frame`。不允许改变原坐标系时使用下文的
默认或显式锚点模式。自动恢复仅在显式指定 `--recover` 时启用。

## 一条序列

在仓库根目录设置 `DATA` 为本次回放实际使用的 `mav0` 目录，`RUN` 为首轮结果，
`DEST` 为新的输出目录。下面示例使用本机缓存的 WorldCode 009 右手单目。

```bash
PY=python3
DATA=$HOME/hmh/data/vslam/tiger_vslam_mocap_v1_960/work/009_rh/mav0
RUN=results/worldcode_mocap_v1/full_v2/009_rh_mono
DEST=results/post_009_rh_mono_$(date +%Y%m%d_%H%M%S)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# 只读首轮位姿、输入时间戳和 IMU，不解码图像
"$PY" scripts/complete_vislam_trajectory.py "$DATA" "$RUN" "$DEST/imu" --evaluate

# 一次命令完成 IMU 补齐、缺口附近 VIBA 和前后对照
"$PY" scripts/complete_vislam_trajectory.py "$DATA" "$RUN" "$DEST/local" --viba --evaluate

# 按首轮记录自动选择，允许无公制位姿时新建局部坐标系
"$PY" scripts/complete_vislam_trajectory.py "$DATA" "$RUN" "$DEST/auto" --recover --evaluate

# 从相同的首轮输入开始，将每个连续段的全部选中帧放入一次联合优化
"$PY" scripts/complete_vislam_trajectory.py "$DATA" "$RUN" "$DEST/all" --viba --scope all --evaluate
```

## 选择处理方式

| 首轮实际情况 | 建议选项 | 结果的坐标系 |
| --- | --- | --- |
| 有可信位姿，先补齐缺口 | 默认只积分 IMU | 首轮 |
| 需要约束单端外推的漂移 | `--viba` | 首轮 |
| 整个连续段一起调整 | `--viba --scope all --revisit` | 首轮 |
| 已发布的尾段有漂移 | `--source online --viba --scope all --revisit --refit-tail-s 1.5` | 首轮 |
| 首发速度和轨迹已经严重失真 | `--source online --viba --scope all --reinitialize --revisit` | 保留首发参考位置，重新估计姿态和运动 |
| 首轮没有任何有效公制位姿 | `--source local --viba --scope all --revisit` | 新建局部坐标系，原点和航向任意 |

最后两种方式供短录制的故障恢复使用。它们会独立重估全部可用状态，请单独保留
结果。脚本不会自动把无锚点的轨迹写入首轮地图。使用 `--source local` 时，
不能把其位姿与首轮坐标系或另一只手的位姿直接拼接。

若首轮中途跟丢，终局轨迹缺失，并且最后一段已经明显漂移，可以只在求解时
释放末端位姿先验。下面以 001 左手首发轨迹为例，在 VIBA 中重新估计最后约
1.5 秒的已发布状态，并用非相邻图像中的重复观测约束整段。这里为长缺口实验
将单端外推上限放宽到 15 秒。长时间外推的纯 IMU 结果可能产生米级漂移。

```bash
"$PY" scripts/complete_vislam_trajectory.py \
    $HOME/hmh/data/vslam/tiger_vslam_mocap_v1_960/work/001_lh/mav0 \
    results/worldcode_mocap_v1/full_v2/001_lh_mono "$DEST/lost" \
    --source online --viba --scope all --revisit \
    --refit-tail-s 1.5 --max-extrapolation-s 15 --evaluate
```

没有真值时去掉 `--evaluate`。真值只在求解完成后参与评分。
单目读取 cam0，双目按 `run.json` 的模式额外读取 cam1。双目需要同步好的相机数据。
若首轮提前终止，可根据 `rs_summary.json` 的行延迟数量恢复模式，或手动指定
`--mode mono` 或 `--mode stereo`。脚本会校验该模式与已有首轮元数据是否一致。
纯 IMU 路径需要 NumPy 和 SciPy。VIBA 另需 OpenCV、PyYAML 和含
`GenericProjectionFactorCal3Fisheye` 的 GTSAM 4.2 Python 绑定。没有这些可选依赖时
仍可以执行第一条命令。应保存与回放时相同的图像、相机标定、掩码和 IMU 文件。
本机验证环境为 Python 3.8.20、NumPy 1.24.4、SciPy 1.10.1、PyYAML 6.0.2、
OpenCV 5.0.0 和 GTSAM 4.2。可在该环境中用以下命令执行合成数据回归。

```bash
"$PY" tests/vislam_completion_test.py
```

## 输入与补齐规则

- 若 `run.json` 标明 `inertial_ba=false`，`trajectory_imu.csv` 仅反映最终地图尺度。
  默认模式和 `--recover` 使用 `online_poses.csv` 的首发位姿，显式指定
  `--source terminal` 会报错。旧归档缺少该字段时沿用下述文件选择规则。
- 默认读取 `trajectory_imu.csv` 的公制机体位姿，以及同时间的
  `inertial_states.csv` 速度、两种零偏和重力。若终局结果不存在或为空，
  从 `online_poses.csv` 的 `odom_from_body` 读取首发机体位姿。也可明确指定
  `--source terminal` 或 `--source online`。在线模式优先使用 `imu_odometry.csv`
  的速度，旧日志缺失速度时才对邻近有效位姿做局部微分。
  未建立公制状态的失败片段无法仅从 IMU 恢复到原世界坐标系。默认流程明确报错。
- 按 `image_selection.csv` 建立目标时轴。该文件缺失时使用 cam0 原始时间。
  `--timeline camera` 可显式要求补到原始相机时间，包含限频主动跳过的图像。
  时间戳以整数纳秒匹配，选中帧和原始图像时间不一致会报错。
- 只补缺失或 `valid=0` 的帧。已有有效的 `imu_bridge` 等状态默认保留。
  可重复指定 `--repair-status imu_bridge` 等参数，主动将指定状态视为待补。
  即使惯性状态日志中仍有这些时刻的记录，也不会将它们用作锚点。
  首发日志没有状态列时，按图像时间戳精确查找 `vislam.csv` 中的状态。
- `--refit-tail-s` 默认值为 0。它仅适用于首发轨迹之后还有未覆盖帧的情况。
  该选项在同一个连续段内找更早的锚点，从这里重新传播初值，去掉其后的位姿、
  速度和零偏先验并用实测像素重估。原轨迹、纯 IMU 补齐和原有帧的评分范围
  都保持不变。通过重估的已有帧在 `completion.csv` 中标记为 `viba_refit`。
  如果先前的状态已经整体漂移，释放局部先验仍不能保证恢复正确尺度或世界坐标。
- 使用 `vislam.csv` 中的 `offset_ns` 将图像时间换到 IMU 时钟。需要时用
  `--imu-offset-s` 显式覆盖，正号表示在相机时间上加此偏移后采样 IMU。
  覆盖整套相机到 IMU 的时间偏移时仍保留相机之间的相对曝光时间差。
  终局陀螺仪响应矩阵来自 `multiview_gyro.csv`。输入加速度单位为 m/s²，
  角速度为 rad/s。积分使用插值后的精确端点与每个 IMU 区间的中点测量。
- 起始缺口从后方有效状态反向传播，尾部从前方状态正向传播。内部缺口对两个方向
  的积分结果做平滑过渡，速度包含混合权重的导数，旋转在 SO(3) 上过渡。
  单端外推默认最多 5 秒，可通过 `--max-extrapolation-s` 调整，指定 0 关闭单端外推。
  较长缺口中，初始速度、姿态和零偏的小误差会累积为明显位置偏差。
- IMU 包间距超过 `--max-imu-ms`（默认 20 ms）、IMU 未覆盖或会话切换时，
  禁止跨越该边界联合求解。断流两侧只从各自同侧锚点传播到有数据的位置。
  未补齐的时间戳可在 `completion.csv` 中查到原因。

## 相机首尾略超出惯性测量区间

例如 006 左手单目的首帧经时间偏移校正后，比第一包 IMU 提前 3.147 ms。
默认会保留这个缺口。如果只差几毫秒，可显式增加 `--edge-hold-ms`，用最近一包
角速度和比力做短时零阶保持。只允许在文件首尾使用，并要求 VIBA。如下可将
本例允许的保持时长限制为 5 ms。

```bash
PY=python3
B="$PWD/results/worldcode_mocap_v1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DEST=$(mktemp -d "$B/edge_XXXXXXXX")
"$PY" scripts/run_worldcode_completion.py "$B/full_v4" "$DEST" \
    --cases 006_lh_mono --recover --edge-hold-ms 5 --evaluate
```

该选项默认 0，最大 20 ms，且不能超过 `--max-imu-ms`。只有需补齐的首帧或末帧
机体时戳在此范围内才启用，原始 IMU 文件与相机时戳保持不变。内部丢包、超限的
边界和不同会话不能用该方法连接。优化时增大相应预积分边的噪声方差。
每个使用保持值的新增位姿都需要至少 10 个重投影内点，验证不足会拒绝对应的解。
`filled/` 中的外推只是初值。请检查 `report.json` 的 `input.measured_imu_ns`、
`input.held_ns_by_frame` 和 `viba.status`，以及 `completion.csv` 的
`imu_edge_hold_ns`。负值表示早于第一包，正值表示晚于最后一包，单位 ns。

## 视觉惯性联合优化

`--viba` 会重新读取原图，做分区角点检测、双向光流验证、多视图三角化。
每个相机使用自己的标定和实际行曝光时间。逐行位姿使用陀螺仪积分和短时平移近似，
在两次求解之间更新。视觉因素直接约束原始像素，采用 Huber 损失。
图中同时优化每帧机体姿态、位置、速度、陀螺仪和加速度计零偏，以及三维点。
IMU 预积分连接相邻帧，随机游走连接零偏。首轮有效状态提供软先验，重力、
相机外参和时钟参数保持固定。没有将真值作为约束，也没有将预测像素当作观测。

默认 `--scope gaps` 在缺口前后最多各保留 28 帧上下文，重叠范围合并。
对于长单端缺口，先从可靠边界每次向外推进最多 6 帧，再联合求解整个范围。
`--scope all` 对每个 IMU 和会话连续段构造包含所有选中状态的图，
即使没有缺帧也可使用。每帧目标角点数由 `--features` 控制，默认 200。
两种范围均重新提取观测，和首轮内部的稀疏多视图求解使用不同的观测集合。
全段重估首发轨迹时会放宽已有状态的软先验，为修正跟丢前的累积漂移留出余量。
终局输入和局部求解继续使用更强的边界约束。

可在 `--viba --scope all` 下添加 `--revisit`。脚本先在已优化的同一连续段中查找
相隔至少 5 秒的近邻位姿，再从 cam0 重新双向跟踪旧路标，并用 PnP 和原始行像素
重投影检查误匹配。至少 3 对图像通过检查时才追加求解。对于首发和无锚点输入，
首次校正后会再更新一次三角化、行曝光位姿和复访匹配。每轮重建因子图，避免
同一像素在不同轮次重复计权。图中只新增经过验证且未占用的像素观测。
近邻位姿及 PnP 解均不作为回环约束。若未找到足够的匹配或
复核未通过，保留先前通过检查的解。可在 `viba.windows[].passes` 中查看每一轮的
`phase`、`reason` 和 `revisit_inliers`，窗口的 `accepted_pass` 是实际使用的
轮次下标，从 0 开始。请求复访并不意味着该序列一定存在回环。

### 首发状态严重失真或完全没有位姿

使用 `--reinitialize` 时，脚本在连续段中选取最早可用的公制位姿，先用陀螺仪
减去光流的旋转分量，补偿逐行曝光和相机到 IMU 的杆臂，再通过稳健拟合给出短时速度
初值。初始距离估计为 0.65 m，仅用于引导惯性平滑。正式 VIBA 丢弃这些临时速度约束
和距离假设，使用实测像素和 IMU 预积分约束尺度。单个参考位姿的平移和绕重力的
航向决定坐标系，因此紧约束这四个自由度，允许重力观测继续修正俯仰和横滚。
一个短连续段共用陀螺仪和加速度计
各一组待估计的零偏。该选项会释放原轨迹的速度和绝大部分位姿先验，不能与
`--refit-tail-s` 同时使用。首轮可信时优先保留原有先验。

若首轮在公制初始化前就退出，`--source local` 利用开头最多 2 秒的
陀螺仪和比力估计初始重力方向。初始位置为零，航向无绝对参考，随后运行上述
视觉惯性重估。该模式要求全段 IMU 连续、首轮无有效公制位姿。临时初值不会
作为有效观测，也不写入 `filled/`。它不做单端补齐，因而不使用单端外推上限。
无锚点时只有整段 SE(3) 对齐的误差可计算，没有原帧或独立留出帧误差。
两种重估都会检查光流数量和重投影支持。单目还会检查加速度变化，避免将匀速运动
中无法观测的尺度当作已知量。这些检查不能保证任意运动下均能恢复公制精度。

工具检查代价、原有状态偏移及重投影支持。每个缺口至少一半的待补帧须有
10 个以上重投影内点，并且连续缺乏该支持的区间不能超过 0.5 秒。
没有足够视觉约束时保留纯 IMU 结果。
不能根据代价下降推断真实精度提高。动态遮挡、外参误差和原锚点偏差仍会影响结果。

## 结果和指标

| 文件 | 用途 |
| --- | --- |
| `filled/trajectory_imu.csv`、`.tum` | 首轮有效位姿和 IMU 补齐帧，按原相机时间排序 |
| `viba/trajectory_imu.csv`、`.tum` | 接受的联合优化结果，未接受区间保留补齐值 |
| 两个目录中的 `inertial_states.csv` | 速度、两种零偏、重力和机体状态 |
| `completion.csv` | 全时间轴，输入状态和有效标记、实际使用的锚点、补齐方向、最终状态、会话、连续段及内点数 |
| `report.json` | 缺口边界、剩余帧、耗时、每次求解的状态范围与约束数，以及可选精度 |

`imu_forward`、`imu_backward`、`imu_bidirectional` 表示传播方向。
新增状态中，`viba_visual` 至少有 10 个有效重投影观测，
`viba_inertial` 表示视觉支持不足，位置主要由联合图中的惯性约束决定。
这些状态都属于后处理。补齐不会改变首轮在线发布率、跟踪成功率或失败次数。
若完全拒绝 VIBA，返回码为 2，保留拒绝原因。有公制锚点时另保留补齐目录。
若只有部分区间通过，报告标为 `partial`。拒绝区间保留的单端 IMU 推算可能出现
米级漂移，使用前请检查 `report.json` 中的各窗口状态与 `completion.csv`。
没有符合条件的缺口时默认不重复求解，状态为 `no_eligible_intervals`。

精度单位为 cm。每个阶段的 `all` 使用该阶段全部有真值的位姿；
`shared` 只比较首轮已有的共同时间戳；`added` 固定使用原有时间戳求得的
SE(3) 对齐，再计算新增帧的位置误差。单目 VI 也不缩放。
若原有位姿中少于 3 帧具备同步真值，只计算有足够样本的全段精度。
2 秒相对平移误差允许 ±20 ms 时间偏差，统计有效配对数，跨断流、跨真值空洞
或不同缺口的新增帧不互相配对。没有有效配对时该数值为空。
比较补齐收益要同时看 `shared`、`added` 和覆盖时长，避免不同时间范围造成偏差。

## 批量复核保存的动捕记录

输入为 `run_worldcode_mocap.py` 的输出目录。新批次会在 `meta/编号_手腕` 下保留
标定、时间戳、IMU 和可用真值。纯 IMU 补齐可以直接使用该目录作为 `DATA`。
需要原始像素或旧批次未保存 IMU 时，批量工具会沿用冻结的标定和图像准备脚本，
从本机缓存恢复原图，每次只临时解码一侧手腕。已写完首轮指标的组合才会被处理。
批量入口使用首轮目录中的 `index.csv` 和各组合的记录核对编号、手腕和模式。
已有归档时无需原来的动捕库。解码不传入真值，使用 `--evaluate` 时仅在求解后
读取首轮 `meta/编号_手腕/state_groundtruth_estimate0/` 中的同步真值。未提供真值时
省略该选项即可。需要重新解码时脚本会核对保存的时间戳、标定及已有 IMU 测量。

较早的批次有时只保存了每路传感器的标定结果，清单中没有按日期归档的标定输入。
这时批量工具从原缓存的 `calib/YYYYMMDD.yaml` 取回标定，连同首轮准备脚本和掩码
复制到新输出下的 `preparation_inputs/`，记录文件摘要。解码后会逐项比对首轮保存的
cam0 时间与相机标定、IMU 标定，以及首轮留存的 cam1 数据和 IMU 测量。
比对失败会停止处理该组合并保留原因。原始批次不写入任何新文件。
`verified_legacy_inputs` 标记通过此次重建核对的组合。

```bash
"$PY" scripts/run_worldcode_completion.py results/worldcode_mocap_v1/full_v2 \
    "$DEST/batch" --scratch /dev/shm --viba --evaluate --ids 9 --modes mono stereo
```

可通过 `--cases 009_lh_mono 009_rh_mono` 限定组合。再次执行相同配置可继续处理
新增记录，已有成功和失败条目都保留。更换代码或求解选项请使用新目录。
`completion_metrics.csv` 汇总逐条原始、补齐、联合优化和新增帧的误差、
补齐帧数、仍待补齐帧数及其中具有视觉支持的帧数。

可随时读取已完成的条目，按采集日期、模式和手腕重新汇总。

```bash
"$PY" scripts/report_worldcode_completion.py "$DEST/batch"
```

`statistics/cases.csv` 保留所有条目，包括没有公制锚点和拒绝优化的失败记录。
`statistics/summary.csv` 中的覆盖率分母包含已知输入长度的失败记录。
`complete` 统计后处理输出无缺帧的条目，`accepted` 统计所有请求的 VIBA 窗口
均通过检查的条目。误差中位数、P90 和改善条数仅在通过全部窗口且对照双方都有
对应指标的同一组记录上计算。`meets_1_5cm` 还要求覆盖完整、全部输出有真值且
两项误差都严格小于 1.5 cm。存在多种首轮输入时，`terminal.csv`、`online.csv`
分别汇总终局和首发位姿来源。后者的补齐结果也属于离线结果。`local.csv` 单独统计
无锚点的局部重建。此时 `filled_frames` 为 0，实际恢复数量看 `post_frames`。
`scored_*_median` 和 `scored_*_p90` 是有两项精度的已接受 VIBA 结果的统计，
不要求存在补齐前的对照。只比较相同时间戳时请用 `shared` 组。

自动恢复还会统计无需补齐的完整首轮输出。`unchanged_complete` 表示原帧已齐全、
未运行 VIBA 且原样保留的记录。`usable_complete` 包含这些记录与通过全部窗口且
补齐的输出，要求本次处理没有报错。仅靠 IMU 写满但 VIBA 被拒绝的不计入。
`usable_scored`、`usable_full_truth` 和 `usable_meets_1_5cm` 依次给出可评分、
全部有真值和两项同时达标的可用整段数。`usable_frames` 为这些输出中有同步真值
的帧数，轨迹实际输出帧数看 `post_frames`。

下面针对两条已归档的首次失败记录分别运行。007 右手只有很短的首发轨迹，
074 右手没有任何公制位姿。这两次处理的轨迹坐标系不同。

```bash
PY=python3
B="$PWD/results/worldcode_mocap_v1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DEST=$(mktemp -d "$B/recovery_XXXXXXXX")
"$PY" scripts/run_worldcode_completion.py "$B/full_v3_mono" "$DEST/short" \
    --cases 007_rh_mono --source online --max-extrapolation-s 25 \
    --viba --scope all --reinitialize --revisit --evaluate
"$PY" scripts/run_worldcode_completion.py "$B/full_v3_mono" "$DEST/empty" \
    --cases 074_rh_mono --source local --viba --scope all --revisit --evaluate
"$PY" scripts/report_worldcode_completion.py "$DEST/short"
"$PY" scripts/report_worldcode_completion.py "$DEST/empty"
```
