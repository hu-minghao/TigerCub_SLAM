# WorldCode 合并验证的方法与复现

**测试日期 2026-12-26（基准数据采自 2026-12-25 至 26 日）**　·　[2026-12-26 测试总报告](../vislam-2026-12-26/report.md)

[实测与取舍](report.md) · [逐文件去向](files.csv) · [评审](../../design/worldcode-integration.md) · [合入前单目基准](../mono-vio-7ed5b27/report.md)

本页的 `main` 指首次合并提交 `a217b27`。后续开启 `--track-outliers` 的单目和双目复测见[移动前景专项](foreground.md)，两批记录分开统计。

## 三份实现

| 代号 | 来源 | 用途 |
| --- | --- | --- |
| `local` | `7ed5b27` 的 Release 程序。其后 `0342136` 只增加文档 | 冻结的主线基准 |
| `remote` | `b9663ea`，单独构建 | 在有对应实现的鱼眼序列上直接比较远端行为 |
| `main` | 主线与上述远端的选择性合并 | 验证合并后的实际运行行为 |

同一台 i7-11800H，Ceres 1.14、Release、无界面，OPENBLAS、MKL 和 OMP 各限制为一个线程。各主回放串行启动。旧基准首轮 MH_01 与另一条回放有负载重叠，详见[原始记录](../mono-vio-7ed5b27/method.md)。本轮部分终局求解与低优先级输入准备、评分或单独构建重叠。不同批次的 CPU 频率、后台负载和异步任务交付时刻都有变化。耗时按观测值报告，不将整段墙钟时间差解释为某一算法的独立收益。

每个常规配置跑两次。对照包括失败和覆盖不足的情况。只在单独的固定调度诊断中每个版本各跑一次，核对完整文件和首个分歧点。这组不计入常规结果。

## 如何读各表

| 文件 | 内容 |
| --- | --- |
| [summary.csv](metrics/summary.csv) | 每配置两遍的完成数和连续数。误差和耗时汇总只使用完成的试验，单次固定调度诊断另列 |
| [latency.csv](metrics/latency.csv) | 完成试验的整个窗口更新率、历史求解耗时、两种发布延迟，不含固定调度诊断 |
| [across.csv](metrics/across.csv) | 同一单目序列跨版本、跨标定设置的共同样本，比较时差和外参开关 |
| [gs.csv](metrics/gs.csv) | 原有七条单目序列，另有 Room1 和 Corridor4 双目。每一行对应一次尝试 |
| [calibration.csv](metrics/calibration.csv) | 各次的初始和末次时差、旋转平移实际更新次数、末次提交的外参与官方参考矩阵、导出一致性 |
| [field.csv](metrics/field.csv) | ISuit 单目、原始双目和另存标定的双目。只评估启动、跟踪、延迟与覆盖 |
| [stress.csv](metrics/stress.csv) | Room1 可控读出畸变、一个移动前景和四个移动前景。保持在线估计的全部输入帧 |
| [first-interval.csv](metrics/first-interval.csv) | 在第一个遮挡时段对完整和未完成试验取共有前缀，单独定位失败原因 |
| [segments.csv](metrics/segments.csv) | 同一组完成试验在遮挡时段内和时段外的 2 s 漂移 |
| [identity.csv](metrics/identity.csv) | 两版同次和同版两次输出的 SHA-256、首个不同字段所在帧和首个不同位姿所在帧 |
| [clocked.csv](metrics/clocked.csv) | 同步历史图、固定调度的回归诊断 |
| [readout.json](metrics/readout.json) | 模拟输入几何参数、前景面积统计、直接图像对照 |
| [field-input.json](metrics/field-input.json) | 录包计数、配对时间差、读出假设和独立的右目旋转检查 |
| [completion.json](metrics/completion.json) | 单独运行 IMU 补齐和离线 VIBA 的各阶段结果 |
| [startup.json](metrics/startup.json) | 使用同一组曝光的 VINS-Mono 启动对照 |
| [recipes.json](metrics/recipes.json) | 测试程序、输入清单和配置摘要，完整 YAML 与程序参数，供下文的复现脚本读取 |

- `completed` 要求读完该组的完整时间轴并正常结束。`exposures` 是该时间轴长度，`last_frontend` 是从 0 开始的末次前端计时帧号。未完成试验在失败列保留原因，其缺失的整段误差留空。失败前耗时仅作定位依据。
- `exact_after_vi` 检查首次 VI 初始化至末帧的发布时戳是否逐帧等于选中曝光。`continuous` 还要求只有一次初始化、单段 IMU 里程计、无中断、无超时、无跟丢或重定位、最后一帧为有效视觉跟踪。短时拒绝和惯性桥接另外计数。`imu_gaps` 以实际高频输出相邻间隔超过中位数 1.5 倍为准，和原始 IMU 数据中超过 20 ms 的缺口是不同统计。
- `visual_s` 是视觉初始帧对中第二帧的传感器时间。`first_publish_s` 是真实首发机体位姿对应的曝光相对首个输入的秒数。`first_input_s` 还考虑视觉初始化已读取的最远帧。`first_online_wall_s` 用单调时钟量取读第一张图到首发的耗时。旧版未记录的数据留空。视觉预览、离线补帧、维持预测均不提前首发时刻。
- ATE 和 2 s RPE 使用 IMU 机体位置。每条轨迹独立做一次刚体 SE(3) 对齐，单位 cm，不拟合尺度。`odom_*` 来自 `online_poses.csv` 中首发的 `odom_from_body`，`map_*` 来自同文件的 `map_from_body`。`final_*` 仅在 `inertial_ba=true` 且整段完成时读取 `trajectory_imu.csv`。`imu_ate_cm` 和 `imu_2s_cm` 来自 `imu_odometry.csv` 中可匹配真值的实际高频包，时间轴与相机帧不同。
- 原序列按同一数据集、相机模式和标定设置，在所有完成版本和两遍重复间取交集。受控实验还跨同一场景的所有完成处理组取交集。使用仓库的 [compare_vislam_repeats.py](../../../scripts/compare_vislam_repeats.py)，不按误差筛帧。`native_*` 为每条轨迹独立可评区间。`samples` 和 `pairs_2s` 给出样本与有效帧对数，2 s 帧对不跨有效真值分段或发布中断。与[上一份报告](../mono-vio-7ed5b27/method.md)跨标定组的 `shared_*` 口径有别。
- 前端耗时取 `frontend_stages.csv` 的 `frontend_total_ms`。平均、分位数和 `within50_pct` 只取有完整计时的行，`within50_all_pct` 再用全部输入为分母。`over500` 是计时中超过 500 ms 的帧数。启动过程不在常规跟踪计时内。`duration_s` 包含播放等待、终局求解和写盘。`final_solve_s` 只合计多视图各阶段求解器时间。文中多次 ATE 取算术平均，汇总分位数用所有计时行重算。
- 汇总中的 `by_next_pct` 把每行前端耗时与该帧到下一次实际曝光的间隔比较，跳过没有下一帧的末行。`period_pairs` 为有效行数，`median_period_ms` 为相邻曝光间隔中位数。`*_range` 是完成试验中该误差最大值减最小值。只有一次完成时差值为零，不能从中推断重复性。
- `accepted_full_hz` 是 `vislam.csv` 中 `status=fused` 且 `latest_only=0` 的次数除以首末两次融合的传感器时间跨度。`viba_full_*` 取对应的 `vislam_timing.csv` 中的 `solve_ms`，`history_solve_p50_ms` 另取异步历史图求解时间。线程间可能并行，这些数不能相加得到单帧耗时。
- `scheduled_exposure_*` 用每帧估计的时差把曝光换到 IMU 时钟，再对相邻 IMU 包的计划回放时刻插值，与该帧实际发布时间比较。跨发布段、超过 20 ms 的 IMU 缺口或没有覆盖的位置无法插值，`timed_matches` 是可比的帧数。提前发布单独计数，延迟下限为零。`imu_lag_p95_ms` 是高频包从计划到实际发布的延迟。`imu_prediction_age_p95_ms` 是传播相对最近状态锚点的年龄。这里使用[运行时统计脚本](../../../scripts/vislam_runtime_report.py)，只能说明本机回放时序。
- `T_BC` 满足 `p_B = R_BC p_C + t_BC`，B 为 IMU、C 为左相机，4×4 矩阵内平移为米。`nominal_ms` 是项目初值，含 KITTI 的 +55 ms，时差按 `t_imu = t_cam + Δt` 定义。官方空间参考见[标定来源](../mono-vio-7ed5b27/metrics/official.json)。时差没有独立真值。使用 `vislam.csv` 末次提交值，实际释放参数且接受更新才计数。对每个完成试验，用两份输出逐帧重算 `inverse(T_WB) * T_WC`，检查与标定日志的最大差异。若终局关闭，这项检查只核对外参导出，绝不把末时刻地图输出当终局精度。

## 重放任意已测配置

在仓库根目录运行。每个版本使用各自的可执行程序。`list` 列出配置键和所需输入代号。省略 `--output` 时只检查参数，指定该选项将运行一次并在新目录中保存配置和 `run/`。第二次请另选新目录。脚本会提示与记录摘要不同的二进制或传感器清单，重新编译后程序摘要可能变化。

```bash
P=docs/benchmarks/worldcode-merge/reproduce
BIN="$PWD/build-headless/extras/tiger_vslam"
OUT="results/worldcode-check-$(date +%Y%m%d-%H%M%S)"
python3 "$P/replay.py" list
python3 "$P/replay.py" main/MH01/mono/fixed "$BIN" "$HOME/data/euroc/MH_01_easy/mav0"
python3 "$P/replay.py" main/MH01/mono/fixed "$BIN" "$HOME/data/euroc/MH_01_easy/mav0" \
    --output "$OUT/mh01-1"
```

`fixed` 固定相机外参和时差。`rig` 同时估计旋转和平移。`clock` 只估时差。`joint` 同时估计两者。`axis_fixed` 额外锁定鱼眼配置的 IMU 残余轴系旋转。EuRoC 和 TUM VI 常规组开启异步历史图、重力对齐回环和终局多视图 BA。KITTI 00 使用 [车载预设](../../../config/kitti00-vio.yaml)，关闭 GNSS、回环与终局。其原始 OXTS 间断和单独尝试终局失败的原因见[首次基准](../mono-vio-7ed5b27/method.md)。

`identity.csv` 按相同相机时间戳比较。`reference` 和 `test` 的末位为第几遍。`equal` 核对整份文件，`first_unmatched` 标出首个只在一边出现的曝光，`first_field` 比较共同曝光的整行。`first_pose` 比较数值，`online_poses` 只看 `odom_from_body`。`first_above` 标出两份导出平移差大于 10⁻⁶ 或姿态差大于 10⁻⁴ 度的第一帧，只用于追踪分歧。平移差取各文件的原坐标单位，启动前单目视觉结果可能尚未获得米制尺度。`first_support_change` 比较 `progress` 的状态、有效性、关键帧标记与观测数。上述阈值不参与任何精度计算。

固定调度组 `locked` 使用单个数值工作线程、`--offline-imu --history-mode sync --loop-model off --online-only` 和 `deterministic_vi_replay: true`。改变调度及回环会改变算法路径，因此只在该组内部比较新旧版。

## 实机录包

此复现脚本只适用于本次 960×768 左手双目 mono8 录包及配套的 `intrinsics.yaml`、`intrinsics1.yaml`、`extrinsic.yaml`。需要 ROS 1 Python、OpenCV、NumPy、SciPy 和 PyYAML。普通 WorldCode 输入请按[正式适配说明](../../getting-started/worldcode.md)准备。原始录包和测试轨迹均不提交 Git。

```bash
source /opt/ros/noetic/setup.bash
BAG="$HOME/data/gripper/ISuit-V3_2026-06-08-18-21-50_0_mono8.bag"
RIG="$HOME/data/left_gripper/left_gripper_stereo"
python3 "$P/isuit_bag.py" bag "$BAG" "$RIG" "$OUT/isuit"
RAW="$OUT/isuit/mav0"
python3 "$P/replay.py" main/ISuit/mono/rs "$BIN" "$RAW" --output "$OUT/live"
python3 scripts/check_worldcode_stereo.py "$RAW" --output-mav0 "$OUT/checked/mav0"
python3 "$P/replay.py" main/ISuitChecked/stereo/rs "$BIN" "$OUT/checked/mav0" \
    --output "$OUT/stereo"
python3 "$P/isuit_bag.py" subset "$RAW" "$OUT/live/run/image_selection.csv" \
    "$OUT/legacy/mav0"
```

原始左目 899 帧、右目 886 帧，按头时间戳单调一对一匹配 886 对。使用真实右目曝光时刻。`--image-rate-hz 20` 选出 591 对，全部 6002 条 IMU 保留。旧版没有同样的限频入口，`ISuitLegacy` 使用上面的选帧子集，`ISuitCheckedLegacy` 对另存的标定目录执行同一 `subset` 命令，二者不带掩码。所有新版选帧与该子集逐个时间戳核对。左手掩码来自仓库 `config/fisheye_masks/ISuit-V3`，仅作静态区域限制。

采用测试行延迟 38.04 µs、中心时差 −17.1 ms。前者来自 19.02 µs 以高度缩放 0.5 换算。IMU 噪声密度取加计 0.1、陀螺 0.01，随机游走取 0.001 和 0.0001。这些参数是本次复现实验的假设，尚缺独立标定与同步位姿真值。`ISuitChecked` 只用首对图像估计右目朝向，在未参与拟合的图块上验证。旋转可以吸收部分镜头或时间误差，不能将该副本当作官方外参。

| 组 | 相对于完整 WorldCode 预设的变化 |
| --- | --- |
| `legacy` | 常规鱼眼预设，使用相同的 591 帧，保留时差，关闭 RS 和射线过滤。作为整体对照 |
| `rs` | 完整 WorldCode 预设，按行校正与后置射线检查开启，前置过滤关闭 |
| `rs-dynamic` | 再加 `--track-outliers`，完整运行 |
| `rs-off` | 关闭 RS 相关路径和射线检查，保留选帧、掩码和其他 WorldCode 预算，只评在线 |
| `rs-no-filter` | 保留 RS，关闭前后射线筛选，只评在线 |
| `rs-no-fast` | 保留 RS，将 `mono_fast_init` 设为 false，只评在线。此开关影响视觉种子路径，不能用来单独推断短窗的贡献 |

### 启动与回溯独立对照

VINS 参考程序使用独立进程，`shared` 模式共享 591 次曝光、逐行图像校正和时差，`--hold -1` 运行到末尾。以进入 `NON_LINEAR` 的时刻为启动，连续保持 2 秒记为稳定。Tiger 使用首个在线机体位姿，另核对后续连续性。两者定义有差别，本实验只比较启动行为。可选依赖与流程见[对照指南](../../getting-started/mono-vio-startup.md)。

本次外部源码为 `VINS-Mono-Opencv4` 的 `8acf645`。按对照指南构建 `build-vins` 后，单条录包可直接调用与批量脚本相同的 `run_case`。`RAW` 和 `OUT/live/run` 沿用上文准备的输入与已完成的首发对照。

```bash
PYTHONPATH="$PWD/scripts" python3 - "$RAW" "$OUT" <<'PY'
from pathlib import Path
import sys
from run_vins_mono_init import run_case
raw, report = (Path(p).resolve() for p in sys.argv[1:])
bins = [Path("build-vins/scripts/vins_mono_init/vins_init_" + name).resolve()
        for name in ("reader", "estimator")]
case = report / "vins"
case.mkdir()
(case / "isuit_mono").symlink_to(report / "live/run", target_is_directory=True)
run_case(case, case, "isuit", "shared", raw, bins, -.0171, -1)
PY
```

补齐实验使用 GTSAM 4.2 Python 绑定，输入是已保存的 Room1 单目 `fixed` 首发轨迹。将 `RUN` 设为该次回放的输出目录。`--max-extrapolation-s 8` 允许补齐首发前 7.70 秒。填补只读首轮文件，评分在计算结束后才读真值。新增帧误差用原有帧求出的刚体变换，新增部分不参与对齐。该工具的 2 s 帧对时间容差为 20 ms，与主表分开记录。

```bash
python3 scripts/complete_vislam_trajectory.py "$ROOM1" "$RUN" "$OUT/post" \
    --source online --viba --max-extrapolation-s 8 --evaluate
```

## 有真值的受控实验

`ROOM1` 指向[已适配的 Room1 512×512](../../getting-started/dataset-commands.md) 的 `mav0`，需含两路 `exposure.csv`。生成器只读取相机标定、图像与 IMU，将真值链接给独立评分工具。输出为新目录，未增加前景的图像在同一文件系统上用硬链接复用。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 "$P/room1_stress.py" "$ROOM1" "$OUT/stress"
python3 "$P/replay.py" main/Readout/mono/rays "$BIN" "$OUT/stress/readout/mav0" \
    --output "$OUT/readout-rays"
python3 "$P/replay.py" main/Readout/mono/uncorrected "$BIN" "$OUT/stress/readout/mav0" \
    --output "$OUT/readout-uncorrected"
ln -s readout-rays/run "$OUT/rays"
ln -s readout-uncorrected/run "$OUT/uncorrected"
python3 scripts/compare_vislam_repeats.py --tum-vi "$OUT/stress/readout/mav0" \
    --tiger "$OUT/rays" "$OUT/uncorrected"
python3 "$P/segments.py" "$OUT/stress/readout/mav0" "$OUT/rays" "$OUT/uncorrected"
```

评分脚本要求每个 run 的目录名唯一，因此用不同名称的符号链接进行对照。整段失败的尝试保留覆盖和失败原因，不传入完整轨迹评分。上例重算仅逐行畸变时两个处理组共有的曝光。要复现原表的分母，请把该场景和相机下所有完成组的两次输出都列入，包含相应的原主线和远端构建。对 `across.csv` 使用同样的 `compare_vislam_repeats.py`，每条序列同时列入两版所有已完成的单目标定设置。

逐行曝光以光心行为参考，行延迟 60 µs，全幅名义读出 30.72 ms。生成器用原始陀螺仪在每行时间区间的中点插值，经相机外参旋转 KB4 射线，作稠密重采样。校正器从参考射线迭代反求源行，用积分姿态和网格映射校正。未模拟曝光模糊、相机平移引起的逐行视差或完整物体运动学。三个场景具有相同的相机时间、IMU、真值和标定。

- `Readout` 仅逐行旋转畸变。
- `Moving` 在 12–30 s、51–69 s、92–116 s 加入 0.95 m 处的移动纹理平面，共 1200 帧。
- `Crowd` 在相同时段用四个不同频率的移动平面，深度分别为 0.83、1.09、1.36 和 1.72 m。两眼从同一组平面计算投影，近景覆盖远景。合成器不把前景区域提供给算法。

分段评价读取生成器写出的 `settings.json`。`during` 表示三个半开时段的并集，`outside` 为其余时段。`Readout` 也在相同时段评分，作为没有加前景的对照。位置均方根误差 `aligned_rmse_cm` 使用全段共同曝光拟合的一次刚体变换。2 s 帧对的两个端点须处于同一连续时段，切换前后的跨界帧对不计入分段结果。时段外可能仍有此前遮挡积累的误差。

只有 `segments.py --first-interval` 用于比较失败前的表现。此时可以加入未完成试验，取第一段 12–30 秒内的共同有效曝光，所有方法都使用相同的 2 s 帧对，排除跨真值段或会话中断的帧对。表中保留分母、首末帧号和射线检查、近点占优及三视图恢复计数，无法获得的旧版计数留空。这些局部 RPE 不参与整段排名。

各组使用常规鱼眼配置和完整 2821 帧，关闭终局，只测在线。`legacy` 为原主线，`uncorrected` 为合并版关闭 RS 和后置检查，`corrected` 开启 RS 相关路径但关闭射线筛选，`rays` 再开后置检查，`dynamic` 再开前置过滤。前两类比较还会影响 RS 恢复、关键帧、近点和初始化决策。只对逐行图像变换的直接验证通过下面的独立 SDK 程序完成。

```bash
cmake --install build-headless --prefix "$PWD/$OUT/sdk"
cmake -S "$P" -B "$OUT/probe" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$PWD/$OUT/sdk;$PWD/_deps/fbow"
cmake --build "$OUT/probe" -j2
"$OUT/probe/readout_residual" "$ROOM1" "$OUT/stress/readout/mav0" \
    >"$OUT/readout-residual.csv"
```

该对照在 8 位灰度图上逐帧计算与原图的平均绝对差，包含整幅像素和每边裁去 20 像素的内部区域。没有剔除运动小或插值后误差变大的帧。

对前景区域的角点密度单独做输入诊断。以下命令只读合成左图，与估计器和评分逻辑相互独立。

```bash
python3 "$P/foreground_corners.py" "$OUT/stress"
```
