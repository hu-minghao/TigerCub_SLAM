# 在 WorldCode 上核对单目 VIO 启动与前端耗时

## 回放一只手

按 [WorldCode 数据准备](worldcode.md) 得到有 KB4 标定、时间戳、图像和 IMU 的 `mav0`。对比单目和双目时两者要使用相同的 cam0 时间轴。准备阶段可解码双目，或用 `--monocular --paired-timestamps` 只解码配对后的左目。

以下命令从仓库根目录运行，使用 Release 版 Qt 程序。时间偏移仅为本次标定的 ISuit-V3-01350F61 样例，符号为 IMU 减相机，其他设备应换成各自的标定。每条命令单独运行，前一次回放退出后再开始下一条。

```bash
export TIGER_VSLAM_BIN="$PWD/build/extras/tiger_vslam"
LH=/path/to/left/mav0
RH=/path/to/right/mav0
OUT="results/worldcode_live_$(date +%Y%m%d_%H%M%S)"
COMMON=(--gui --worldcode --monocular --rolling-shutter --image-rate-hz 20
        --track-outliers --imu-solver multiview)

scripts/run_vislam_accuracy.sh "${COMMON[@]}" --imu-offset-s -0.01225 \
    --rs-time-offset-ms -12.25 "$LH" "$OUT/left"
scripts/run_vislam_accuracy.sh "${COMMON[@]}" --imu-offset-s -0.01325 \
    --rs-time-offset-ms -13.25 "$RH" "$OUT/right"
```

默认异步维护历史图，启用 4 自由度 VI 回环，回放结束后做全程多视图 VI 联合优化。只测在线阶段时把 `--imu-solver multiview` 替换成 `--online-only`。无界面时去掉 `--gui`。双目去掉 `--monocular`，并准备含 cam1 的数据。可独立运行[补齐工具](vislam-completion.md)，补齐结果不参与在线初始化计时。

## 如何判断启动成功

视觉有了相对运动后，还需要估计重力、速度、IMU 偏置和米制尺度。查看以下文件区分视觉起步、首次在线输出和终局轨迹。

| 文件 | 检查内容 |
| --- | --- |
| `image_selection.csv` | 输入降频后的相机时间戳。按时间选帧，IMU 保留全频。 |
| `monocular_initialization.json` | 视觉模型、初始帧、最大实际请求帧、预读缓存命中次数及视觉启动墙钟时间。 |
| `mono_alignment.csv` | 逐候选记录尺度、激励、位移残差、加速度计偏置秩、可观测性、前后两次解是否一致。 |
| `online_poses.csv` | 首次发布米制位姿的图像时间戳与会话。终局回填不能改变这份记录。 |
| `frontend_stages.csv`、`frontend_timeline.csv` | 前端计算分解、发布节拍及实际单调时钟。20 Hz 时每帧平均预算为 50 ms。 |

批测汇总中，`initialized_s` 是内部 VI 初始化成功的曝光时刻，`first_s` 从首张选中曝光到首个在线米制位姿所属曝光。初始化可能前看多帧，`first_input_s` 还计入为了验证视觉种子而已读取的最远图像，不计异步预读但未请求的图像。`first_online_wall_s` 从读第一张图开始，直到前端发布对应帧，含计算、排队和回放等待。旧版日志缺失字段时不推算。比较前端 p95、最大耗时、超 500 ms 帧数与显示帧率时，应单实例运行，一并记录是否有实时回放、GUI 和后台负载。

## 快速启动的适用范围

- 配置见 [vislam-worldcode-fisheye-mono.yaml](../../config/vislam-worldcode-fisheye-mono.yaml)。固定外参和时间偏移、开启 `mono_fast_init`、异步历史图、滚动快门和多视图单目 VI 时，系统增加短时间窗候选。已有的标准初始化会继续尝试。
- 先用陀螺仪预积分约束两视图相对旋转。对于小视差的高支持候选，必要时在陀螺仪先验附近细化旋转，用后续图像检验三角化结果。这一步借鉴了 DRT 初始化中分离旋转与平移方向的思路。不会把本次小幅修正写回全局标定。
- 短窗取 19 帧，检查实际跨度在 0.85 到 1.20 秒之内。只在旋转很小、平均比力接近重力且原偏置秩为零时单独估计竖直分量。仍然要求位移激励、拟合残差、偏置和连续两次尺度及重力估计通过检查。静止、纯旋转或匀速而没有尺度信息时可能一直等待。
- 启动后，如果较长的历史图连续三次提供一致的深度比例，系统还会检查同一曝光上倾角和加速度计偏置变化是否相符。此项附加校正至少等待 3 秒，只允许首次重建先验时使用，遇到跟踪缺口后关闭。
- 启动读图有界预取，后向光流优先检验当前帧可见的候选。使用实时预算和异步历史图的单目 VI 默认关闭 OpenCV 的 OpenCL 探测，避免[首次 ORB 检测停顿](../benchmarks/suzhou-mono-vi-2026-12-27/relocalization.md)。启动脚本和可执行程序均保留用户指定的 `OPENCV_OPENCL_RUNTIME` 或 `OPENCV_OPENCL_DEVICE`。加 `--check-config` 可查看 `opencv_opencl_runtime`。
- 米制对齐后，异步 RS 单目模式在原图上补点时，LK 最多迭代 20 次，收敛阈值为 0.01 像素。反向检验、三角化和重投影门限仍然保留。常规跟踪、对齐前补点及对比度增强后的重试仍使用 40 次和 0.001 像素。

快速启动不会保证每帧都在 50 ms 内完成。若发现卡顿，先按帧号对齐 `frontend_stages.csv` 与 `tracking_budget.csv`，核对位姿估计和惯性优化各自的时间、补点搜索的候选数及有效观测数。再对比 `frontend_timeline.csv` 的发布时间间隔与图像时间间隔，检查是否持续积压。

## 在同一批曝光上运行 VINS-Mono 对照

这是可选的离线对照工具。需要本机 VINS-Mono 源码，根目录下应包含 `vins_estimator/`、`feature_tracker/`、`camera_model/`。以下用 Linux、GCC、OpenCV 4、Ceres 和已能编译 Tiger 的环境。从普通 Tiger 构建目录复制所需的依赖路径参数，另建一个构建目录即可。默认 Tiger 构建没有 VINS 或 ROS1 依赖。

```bash
VINS_SRC=/path/to/VINS-Mono
cmake -S . -B build-vins -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/_deps/fbow" -DBUILD_TESTING=OFF \
  -DVSLAM_ENABLE_QT_GUI=OFF -DVSLAM_ENABLE_LEGACY=OFF \
  -DVSLAM_VINS_MONO_ROOT="$VINS_SRC"
cmake --build build-vins --target tiger_vslam vins_mono_init -j2

# 清单和缓存的组织方式见 WorldCode 数据指南的批量评测小节
SET=/path/to/sfm_release_eval/datasets/v1.0
CACHE=/path/to/cache
BATCH=results/worldcode_startup
python3 scripts/run_worldcode_mocap.py --dataset "$SET" --cache "$CACHE" \
  --binary build-vins/extras/tiger_vslam --output "$BATCH" --ids 9 --modes mono
python3 scripts/run_vins_mono_init.py "$BATCH" results/vins_startup \
  --build-dir build-vins --cases 009_lh 009_rh --modes shared
```

`run_worldcode_mocap.py` 创建含配置、掩码和标定快照的批次。已有批次时可直接从第二条 Python 命令开始。两条命令分别去掉 `--ids 9` 和 `--cases 009_lh 009_rh` 可运行整张清单。可用 `--scratch` 指定临时解码目录。仅指定一只手且已有该手传感器元数据时，`--mav0 /path/to/mav0` 可复用相同的已解码序列。工具检查传感器文件和 20 Hz 选帧时间戳。缓存可恢复续跑，更换可执行文件、数据批次或计时设置后需要新的输出目录。

| 模式 | 跟踪图像 | 送入 VINS 估计器 | RS 与同步 |
| --- | --- | --- | --- |
| `shared`，主对照 | 与 Tiger 一致的 20 Hz | 不二次降频 | 图像端陀螺仪校正，时间偏移固定 |
| `shared10` | 同上 | VINS 的 10 Hz 发布控制 | 同上 |
| `native` | 原始频率 | VINS 的 10 Hz 发布控制 | VINS 行延时模型与时间偏移估计 |
| `native20` | 20 Hz | 不二次降频 | 同上 |

读取进程输出灰度图、有效区域、时间戳和标定。独立进程编译并调用外部 VINS-Mono 的特征跟踪、SfM、惯性对齐和滑窗估计器。离线输入替代 ROS1 节点通信，兼容层提供所需消息、日志及新版 Ceres 接口。使用固定外参，120 个特征上限，最小间距 30 像素。估计器不读取真值，实测结果对应上述输入协议和本地源码版本。

每种模式保存 `startup.csv`、`summary.csv`，按日期和左右手统计。逐路目录有 `selected.txt`、`events.csv`、`metrics.json` 和 `run.log`。VINS-Mono 的 `first_s` 从第一张选中曝光到首次处理图像后进入 `NON_LINEAR` 的曝光。`stable_s` 取连续维持至少 2 秒的首次启动时刻，期间如重启则重新计时。默认确认 2 秒后停止，`--hold -1` 跑完整条记录，`--hold 0` 只测首发。未启动的手计入分母，分位数仅基于成功的手。这里的 2 秒状态持续时间与 2 秒相对位姿误差是两个不同指标。
