# 单目 VIO 基准测试方法与复现

**测试日期 2026-12-25 至 2026-12-26**　·　[2026-12-26 测试总报告](../vislam-2026-12-26/report.md)

## 数据和边界

测试使用 Tiger VSLAM 提交 `7ed5b278170338dd75f13a4e3f9a111efff404d1`，Intel Core i7-11800H，Release（`-O3 -DNDEBUG`）。仅使用左相机和 IMU。禁用 GNSS，禁用 GUI，按传感器时钟回放，逐个序列、逐个设置串行运行，每组两遍。原始相机时间、IMU 时间及图像均保留。真值只用于事后评分。

|编号|数据|输入帧|真值可评帧|时长 s|说明|
|---|---|---:|---:|---:|---|
|MH01|EuRoC MH_01_easy|3682|3638|184.05|针孔|
|MH04|EuRoC MH_04_difficult|2033|1976|101.60|按 cam0 的全部帧计数|
|V201|EuRoC V2_01_easy|2280|2240|113.95|针孔|
|Room1|TUM VI room1 512_16|2821|2756|141.00|KB4 鱼眼|
|Room3|TUM VI room3 512_16|2821|2525|141.00|KB4 鱼眼|
|Corridor4|TUM VI corridor4 512_16|1927|1052|96.30|中段约 41 秒没有真值|
|KITTI00|KITTI Odometry 00 和原始 OXTS|4541|4541|470.58|左侧校正相机，对应 2011_10_03 drive 0027|

EuRoC、TUM VI 使用单目精度模式，包含前端、局部 BA、VI 滑窗、异步多视图历史图、4DoF 在线回环和全序列多视图联合优化。KITTI 00 使用项目车载预设，专用驱动关闭历史图、回环和终局联合优化。KITTI 的左相机与 IMU 不是等频同步，原始数据存在 11 个大于 20 ms 的 IMU 间隔，最大约 1.92 秒。额外用同一程序请求终局求解，单独存档，不混入可比的双次重复结果。全部 4,541 帧均已处理，在进入 inertial_ba 后因 `IMU gap at image timestamp` 退出。在 +55 ms 下有 136 个图像曝光落进超过 20 ms 的 IMU 空档，在线日志中共 141 帧记录 imu_gap，后者还包括跨越空档的积分区间。详见 [中断统计](metrics/kitti-terminal.json)和[分段明细](metrics/kitti-gaps.csv)。未插补 IMU，未用 GNSS、带速度的导航解或真值来替代间断的 IMU 数据。

完整运行需要读取到最后一张输入图像并正常结束。首个有效位姿出现在初始化之后，发布帧数和有效真值帧数因而可能低于输入帧数。报告逐次给出首次发布时刻、缺失段和覆盖帧数。主表只使用实际完成的轨迹。未完成的设置单列退出原因、已发布段精度、耗时和末次标定。主表中的共同帧只在完成的运行之间求交集。

## 标定分组

|设置|相机与 IMU 旋转、平移|相机与 IMU 时差|补充说明|
|---|---|---|---|
|fixed|锁定|锁定|EuRoC 与 TUM VI 的项目默认配置。KITTI 显式锁定 55 ms，关闭初始化时差搜索|
|axis_fixed|锁定|锁定|仅对 TUM VI 额外锁定陀螺仪与加计残余轴系旋转|
|rig|在线估计|锁定|允许释放旋转和平移，按可观测性分别决定|
|clock|锁定|估计|允许初始化搜索和后续滑窗时差更新|
|joint|在线估计|估计|空间和时间均允许更新|

鱼眼默认的陀螺仪残余轴系先验标准差为 0.002 rad。当前版本不允许它与相机在线标定同时启用。鱼眼三个在线标定组都设为 0，同时另跑一组轴系锁定的对照。针孔和 KITTI 的对照为 fixed。

开启在线标定还会改变历史点恢复、重观测、部分尺度反馈和大视角重访逻辑。相关分支见 `src/optimization/vislam_history.cpp` 的 Revisit、RememberRecent、archive、RevisitWorker 和 `src/optimization/online_vislam.cpp` 的 RecoverHistoryTracks。因此 rig、clock、joint 相对锁定组的指标表示整套开关的净变化。比较 joint 与 clock 更适合考察已有时间估计时增加外参估计的影响，比较 joint 与 rig 更适合考察已有外参估计时增加时间估计的影响。两者仍然会受到联合可观测性与异步执行顺序的影响。差值均为试验组减去对照组。

## 轨迹定义

- 图像时刻的在线首发取 `online_poses.csv` 中的 `odom_from_body`。这是历史不可回写的发布轨迹。另有地图位姿和回环前位姿，不能与首发里程计混用。
- 高频里程计取 `imu_odometry.csv` 中真实发布且有匹配真值的包，单独计算指标。KITTI 的真值以图像时间标记，评估时按每帧生效的时差插值到包时刻后换回相机时钟。时差插值不改变位姿。
- 终局取实际完成多视图最终 refinement 后的 `trajectory_imu.csv`。仅在 `run.json` 确认启用了惯性优化、日志含实际求解阶段且输出有效时计入。仅在线模式也可能导出同名文件，此时不计终局成绩。终局会使用未来观测，不能作为实时精度。
- 取每条序列所有设置、所有重复运行的共同有效曝光。以 IMU 机体为坐标原点，一条轨迹应用一个刚体变换 SE(3) 对齐真值，不拟合尺度、不分段重对齐。ATE 为三维位置误差的均方根。2 秒 RPE 从起始机体坐标计算相对运动的平移和旋转均方根误差。帧对不跨越真值空白、断档或重启，20 Hz 数据匹配容差为 1 ms，KITTI 采用半个典型图像周期。每次运行另有各自有效区间分数，便于检查交集变化。
- `shared_*` 表示跨全部设置的交集，`online_cm` 与 `final_cm` 使用同一组两轮交集，`*_native_cm` 使用各轨迹自己的有效范围。各次先独立求 RMSE，再对成功轮次的指标求算术平均。Corridor4 联合估计组仅一轮完整。数值单位为 cm、度。KITTI 在文字摘要中转为 m。
- 输出轨迹使用项目评测程序计分，另用独立刚体对齐与帧对选择程序复算共同区间、ATE 和 RPE。保留 `common/<序列>/qa.json` 和每轮的 `matched-all.csv`，可逐项追溯。

## KITTI 分段诊断

[kitti-sections.csv](metrics/kitti-sections.csv) 以首张图像为零时刻，按 30 秒分段，保留一条全程 SE(3) 对齐，不在局部单独配准。每个 2 秒帧对计入起点所属时段，RPE 不跨越 IMU 重启或输出跳段。移动距离比为真值 2 秒位移超过 1 米时，估计位移模长与真值位移模长之比的中位数。该比值有助于判断运动幅度偏大或偏小，不用于修正已经发布的位姿。平方误差占比为该段的误差平方和除以全程误差平方和。逐轮最差帧对另见 [kitti-worst-pairs.csv](metrics/kitti-worst-pairs.csv)。

[kitti-recovery.csv](metrics/kitti-recovery.csv) 按每次断档结束附近的生效时差折回相机时间，分别检查恢复后 5 秒内的视觉拒绝次数和 10 秒内起始的有效 2 秒相对位移。邻近断档的诊断窗口可能重叠，不能相加作为全程计数。

## 耗时定义

前端取 `frontend_stages.csv` 中 `frontend_total_ms` 的有效计时帧。汇总 P90 和 50 ms 内的比例把两遍计时帧合在一起计算，保守占比以所有输入帧为分母。报告另给图像周期内完成比例、首发延时与高频发布间隔。KITTI 相机典型周期约 104 ms，另保留相同的 50 ms 比较基准。各线程并行耗时有重叠，不能直接相加。首轮 MH_01 固定组与另一条本地 KITTI 回放存在负载重叠，两轮数据均保留。

总墙钟时间取进程 real，含读取、按传感器时钟等待、在线计算、终局及写出。终局耗时取日志中进入惯性 BA 到完成之间的时间，含数据关联、搜索、构图、求解和保存。优化器耗时为多视图各阶段 `solve_s` 的和。末阶段 `NO_CONVERGENCE` 表示在给定迭代预算内未达到求解器收敛判据。每次均检查代价变化和实际输出，保留原始状态。仅两次重复不足以给小差异作统计显著性判断。

## 官方标定与最终输出

采用 `T_BC` 将左相机坐标变换到 IMU 机体，`p_B = R_BC p_C + t_BC`。平移以米表示，四元数顺序为 x、y、z、w。时差约定为 `t_imu = t_cam0 + dt`。初始时间基准来自配置，EuRoC 和 TUM VI 为 0，KITTI 为项目估计的 +55 ms。没有独立的时间偏差真值，时差变化不能直接解释为估计误差。

- EuRoC 使用 cam0 与 imu0 的官方 `T_BS`。取 `inverse(T_BI) * T_BCamera`，IMU 变换为单位阵。
- TUM VI 使用 512_16 共享标定，用 `dso/camchain.yaml` 中 `T_cam_imu` 的逆验证适配器的 `T_BC`。Corridor4 以共享的 Room1 文件进行核验。
- KITTI 用同一天官方标定的 `inverse(R_rect_00 * T_cam0_velo * T_velo_imu)` 复合，包含左目校正。原始未校正矩阵另存，避免比较错相机。
- 最终外参取 `vislam.csv` 末行已提交的 `tbc_xyz`、`qbc_xyzw` 和 `offset_ns`，并逐帧用 `inverse(T_WB) * T_WC` 反算复核。旋转差为 `R_est * R_ref^T` 的转角，平移差为两平移向量差的范数，另存三个分量。官方标定是参考值，不代表绝对无误差。不同轮的位姿、矩阵分别记录。
- `src/optimization/vislam_rig.cpp` 按运动激励分别释放旋转、平移、时差，稳定后可以冻结。活动帧统计成功融合且有自由标定维度时的标志，实际更新帧要求已提交版本变化并且参数数值改变。变化门槛为旋转 1e-9 rad、平移 1e-9 m、时间至少 1 ns。初始化单独列出。锁定参数保持不变不能当成在线标定成功。

另在 `activity.csv` 统计每个参数块的分量触限情况。滑窗采用相对于初始化后标定值的增量，旋转为左乘旋转向量，平移为机体系加法。每个旋转分量的限制为 ±0.015 rad，平移为 ±15 mm，时差为 ±10 ms。每轮单步更新上限分别为 0.0005 rad、0.5 mm 和 0.2 ms。单步触限仅统计已提交版本变化时的步长。任一分量在数值容差内触及总限制即记为一帧，冻结后保留该值也记入。三维欧氏距离可以大于单轴上限。触限反映约束生效，不能据此宣称已收敛到真实标定值。

## 复现

保持记录的程序版本和编译选项。基线二进制来自提交 `7ed5b27`，使用 Release 构建，启用 FBoW，关闭 Qt、ROS 和实验性单目逆深度。用当前工作树的文档读取[回放清单](metrics/replay.json)，在仓库根目录调用当时的可执行文件。词袋位于 `data/vocabulary/orb_vocab.fbow`。清单保存各输入传感器文件的摘要，以及针孔、鱼眼和 KITTI 的实际命令行与配置差异。

示例使用 MH01，仅估外参。将程序路径和数据路径改为本机位置。每次使用新目录。将 `MODE` 替换为 `fixed`、`rig`、`clock` 或 `joint`，鱼眼另支持 `axis_fixed`。数据编号可选 MH01、MH04、V201、Room1、Room3、Corridor4 和 KITTI00。

```bash
export BIN="$PWD/build-headless/extras/tiger_vslam"
export CASE=MH01 MODE=rig
export MAV0="$HOME/data/euroc/MH_01_easy/mav0"
export DEST="$PWD/results/replay-$CASE-$MODE-1"
python3 - <<'PY'
import hashlib, json, os, pathlib, re, subprocess
env = os.environ
path = pathlib.Path
manifest = json.loads(path("docs/benchmarks/mono-vio-7ed5b27/metrics/replay.json").read_text())
family = manifest["datasets"][env["CASE"]]["profile"]
job = manifest["profiles"][family]
cfg = job["settings"][env["MODE"]]
base = subprocess.check_output(["git", "show", manifest["commit"] + ":" + job["base"]])
assert hashlib.sha256(base).hexdigest() == job["base_sha256"]
text = base.decode()
for key, value in cfg["overrides"].items():
    text, count = re.subn("^" + key + ":.*$", key + ": " + value, text, flags=re.M)
    assert count == 1
assert hashlib.sha256(text.encode()).hexdigest() == cfg["sha256"]
out = path(env["DEST"])
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists():
    raise FileExistsError(out)
settings = path(str(out) + ".yaml")
with settings.open("x") as f:
    f.write(text)
slots = {"MAV0": env["MAV0"], "OUT": str(out), "CONFIG": str(settings)}
args = [env["BIN"]] + [slots.get(s, s) for s in job["args"]]
runtime = {**env, **manifest["environment"]}
subprocess.run(args + ["--check-config"], env=runtime, check=True)
subprocess.run(args, env=runtime, check=True)
PY
```

使用基线版本的评测脚本，按序列把所有配置的输出目录一次性传给 `scripts/compare_vislam_repeats.py` 的 `--tiger`。目录末级名称须唯一。TUM VI 增加 `--tum-vi`，KITTI 增加 `--kitti`。高频包另用 `--include-imu` 评测，不将 IMU 包的匹配限制加入图像时刻的主评分。运行时统计使用 `scripts/vislam_runtime_report.py`。下例只检查两次同一设置的交集。复现跨设置表时需传齐该序列的全部目录。

```bash
python3 scripts/compare_vislam_repeats.py "$MAV0" \
  --tiger results/replay-MH01-rig-1 results/replay-MH01-rig-2
python3 scripts/vislam_runtime_report.py results/replay-MH01-rig-1 results/replay-MH01-rig-2
```

[返回试验报告](report.md) · [标定结果](calibration.md)
