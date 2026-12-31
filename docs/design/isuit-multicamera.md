# iSuit 手腕三目 VIO 与多相机扩展

建议先让原双目负责初始化、主跟踪和尺度恢复，让其他相机独立跟踪。通过验证的跨相机观测共享原来的三维点，其他有运动视差的观测在窗口里建临时点。所有相机共同约束一份机体位姿和一条 IMU 链。正式启用前应分别检验左右手，尤其要看只加入跨相机共享点时的变化。

实现基于 2026-12-29 压缩包中的完整工作树。该包在 `ae16554` 之上还有未提交内容。旧版 `b9663ea` 的 WorldCode 入口已经处理双目和手腕 IMU，新包还支持 `cam1/capture.csv` 和独立读出时间。本次保留这些行为。

跨录制的主双目标定方法见[多次旋转标定与留出验证](isuit-sentinel.md)。[后续回放](../benchmarks/isuit-sentinel.md)分别比较固定外参、单次修正和多次融合。

三台相机与 IMU 的完整外参和基线估计见[三目联合标定](isuit-full-rig.md)和[三段动捕复核](../benchmarks/isuit-full-rig.md)。

## 一只手是一个刚体

| 刚体 | cam0 | cam1 | cam2 | IMU |
|---|---|---|---|---|
| 左手 | ll | lr | lu | gripper-left-imu |
| 右手 | rl | rr | ru | gripper-right-imu |

相机全名是 `camera-rtsp-<代号>-hand`。FPV 只有双目。头、左手、右手之间会相对运动，不能共用一张固定外参表。三部位联合定位需要多刚体约束和共享世界地图，和这里的单刚体多相机问题分开处理。

这台设备的左右目基线约 47.2 和 46.0 mm。上视镜头相对各自主相机俯仰约 90°，部分视场几乎没有同时观测。只在 cam0 上选点再向两个方向拉光流，会舍弃上视独有的纹理。独立轨迹有助于运动约束。固定基线能直接约束同一个点的米制深度，前提是两条射线有足够的夹角、对应可信、标定和时序准确。仅给独立轨迹增加数量不能保证尺度更稳。

## 从 SenseHub 借鉴的部分

对照版为 `sensehub-forge-algorithm` 的 `1d7a3b3`。其中 `src/sensehub_forge/pose/frontend.py` 的 `track_camera` 产生局部轨迹，`associate` 才决定哪些轨迹代表同一空间点。这个分工适合 Tiger，尤其适合主视与上视只有部分共视的手腕。

| 环节 | SenseHub | 本次 Tiger 原型 |
|---|---|---|
| 时序跟踪 | 各相机独立 LK，按 30 Hz 网格每 3 帧提取描述子 | 原主双目保留既有跟踪，辅助相机独立 LK，在每个选中帧对两边取描述子 |
| 处理不同曝光时间 | 匹配快照允许 20 ms 时差，用陀螺旋转射线 | 准备时允许 10 ms 时差，行校正统一到参考时刻，匹配阶段不再重复旋转 |
| 轨迹合并 | 所有相机对累积双向投票，用并查集合并 | 每路辅助只连主双目，在当前求解图内双向投票，拒绝平票和主点重投影不一致，避免未来帧影响在线结果 |
| 标定 | `pose/calib_check.py` 给非参考相机的小旋转增量加先验 | 默认固定外参，可显式启用每个非参考相机独立的旋转先验 |

同一上视轨迹若无法配到主点，仍有机会通过时序三角化约束运动。若共享成功，主双目的固定光心间距和上视的额外视角可以共同约束点深度。对于误标定、重复纹理或几乎平行的射线，增加匹配数量也可能放大偏差。先比较 `temporal` 和 `combined` 可以看到在已经接入第三路时序信息的基础上，增加关联带来的变化。

## 已实现的链路

1. `scripts/prepare_worldcode.py --trinocular` 将相同手腕的上视视频独立匹配到已有双目时间轴。保持双目帧号和帧数，按单调时间最近邻一对一配对，最大差 10 ms。`cam2/data.csv` 使用 cam0 时间键，`capture.csv` 保留原始时刻，`frame_pairs.json` 保留源帧索引。缺失的上视帧无记录。`sensor.yaml` 的 `T_BS` 是传感器到该手 IMU 的变换，平移单位为米。上视掩码可选，缺失时保留原左右掩码。输入分辨率与原始 KB4 内参按同一比例缩放。
2. `src/io/euroc_reader.cpp` 按时间键取 `camN`。在 WorldCode 滚动快门配置下，`AuxiliaryTracker` 复用 `RollingShutterModel` 和同一份陀螺积分，把各行旋转校正到 cam0 光心行时间。上视缺帧、读出未被 IMU 覆盖时只中断该相机轨迹。曝光差引起的平移仍是误差来源。未开行校正时只应输入已同步图像。
3. `src/frontend/auxiliary_tracker.cpp` 借鉴 `sensehub-forge-algorithm` 的 `pose/frontend.py`。每台辅助相机最多 150 个角点，间距 20 px，双向金字塔 LK 往返误差小于 0.5 px。15 px ORB 描述子相对首帧漂移超过 80 bit 时换轨迹号。当前按每个选中曝光计算描述子。
4. cam0 和 cam1 沿用 Tiger 已跟踪的像素与点关联。上视分别和它们做单位球面极线筛选，门限 0.5°，之后要求双向最近邻、Hamming 距离不超过 50 且小于次优距离的 0.8 倍。两路命中同一个点只投一票，冲突时放弃本次投票。描述子相似本身不传递尺度。
5. `src/optimization/auxiliary_landmarks.cpp` 在当前求解图中重新关联主像素，允许 1.5 px 亚像素调整并拒绝歧义。对主点反投影到辅助图像的误差上限是 3 px。每个相机内，轨迹与主点互为唯一最高票且至少两次命中，才允许共用 XYZ 块。未共享的轨迹至少要有三次观测，射线夹角正弦至少 0.012，三角化后至少四分之三、且不少于三次观测满足距离和投影门限。每个辅助像素最多贡献一次残差。
6. `src/optimization/vislam_multiview.cpp` 的 `Batch::Solve` 同时服务在线 `MetricHistory` 和终局 `SolveMultiviewBatch`。每个有效辅助像素是一条二维鲁棒残差，复用 `vislam_factors.cpp` 的解析雅可比。辅助点在 Schur 消元第 0 组，机体和运动状态在第 1 组。位置、速度、偏置和 IMU 预积分不按相机复制。上视 LK 的标准差下限为 0.75 px，Huber 阈值为 2。这些是原型设置。

对世界点 `X_W` 和机体到世界变换 `T_WB`，第 i 路的预测像素为 `π_i(T_BCi⁻¹ T_WB⁻¹ X_W)`。匹配和三角化使用单位射线，鱼眼大视场不要求相机坐标 z 恒正。在线仅在已到达的活动窗口内投票，离线可使用终局选中的完整视图。真值只供评测。

## 使用和复现

先按仓库说明构建 `tiger_vslam`。本机使用独立的无界面构建目录。从新版源码根运行，`DATA` 指定录制根目录，`CALIB` 指定设备在录制日有效的标定 YAML，`GT` 为主相机光心 TUM 真值。运行定位时可以去掉 `--gt-tum`。做精度对照时需要它。

```bash
export TIGER_VSLAM_BIN="$(realpath ../build/extras/tiger_vslam)"
python3 scripts/prepare_worldcode.py --worldcode "$DATA" --pair left-hand \
  --trinocular --scale 0.5 --calib-yaml "$CALIB" --gt-tum "$GT" --out "$PREPARED"

bash scripts/run_vislam_accuracy.sh --worldcode --offline-imu --online-only \
  --aux-camera 2 --aux-mode combined --track-outliers --loop-model off --no-revisits \
  --rs-time-offset-ms -12.25 --imu-offset-s -0.01225 \
  "$PREPARED/mav0" "$OUT"

python3 scripts/run_auxiliary_ablation.py "$PREPARED/mav0" "$BENCH" \
  --binary "$TIGER_VSLAM_BIN" --offset-ms -12.25
```

时偏沿用 `scripts/run_worldcode_mocap.py` 的 F61 设备配置。右手使用 `right-hand`、RL 真值、−13.25 ms 和 −0.01325 s。这些值不能直接套到另一台设备。回放命令同时覆盖行校正和 VI 时钟，保持两个入口一致。消融脚本开启确定性回放、同步历史图和终局优化，关闭回环和跨时段重访，依赖 NumPy、SciPy 和 PyYAML。应在新目录中运行。另见[本次验证](../benchmarks/isuit-multicamera.md)。

| 选项 | 进入优化的辅助像素 |
|---|---|
| 无 `--aux-camera` | 完全沿用原有单目或双目，磁盘上的 cam2 不会被自动使用 |
| `--aux-camera 2 --aux-mode temporal` | 仅上视时序三角化点 |
| `--aux-camera 2 --aux-mode shared` | 仅经过跨相机投票和重投影验证的共享点 |
| `--aux-camera 2` | 默认 combined，两类互斥，优先使用共享点 |
| `--aux-camera 2 --aux-camera 3` | 逐相机独立跟踪、分别连向主双目。需自行准备两个相机目录 |

摄像头编号从 2 起、不能重复。每个额外目录需要 `sensor.yaml`、`data.csv`、`capture.csv` 和 `data/`，可提供 `mav0/maskN.png`。真实曝光时刻严格递增且不得复用。当前行校正沿用成对模型，要求相同分辨率。WorldCode 转换脚本只为指定手腕生成一台上视相机。

`auxiliary_tracks.csv` 逐帧记录曝光、缺帧、特征和候选数。`metric_history.csv` 只在 `status=optimized` 的行统计已接受的在线求解。`multiview.csv` 记录终局阶段。`auxiliary_pixels` 是本次求解的辅助像素总数，`shared_pixels` 是其中复用主点的数量，`shared_points` 是关联到主点的辅助轨迹数。跨窗口有重叠，不能把各窗口计数相加当成唯一地图点数。

## 可选的相机间旋转微调

`--rig-rotation-sigma-deg 0.3` 启用非参考相机旋转微调，单位是度。YAML 的等价键为 `multiview_camera_rotation_sigma_rad`，单位为弧度，合法范围为 0 到 0.01 rad。命令行优先，默认 0 表示关闭。这个选项不需要第三目，在原始双目上可以单独估计 cam1。手腕的原始鱼眼图像无需转成整流双目。

- **固定项**包括 cam0 和 IMU 的刚体关系、所有光心的机体坐标、相机内参、畸变和时间偏移。既有陀螺轴修正沿用回放配置。完整相机与 IMU 在线标定走另一条路径，当前实现不同时开放这两组外参。
- **优化项**为每台有支持的相机一个三维旋转向量 `δᵢ`，在该相机的局部坐标右乘 `R_BCi = R_BCi,nominal Exp(δᵢ)`。光心固定，所以投影使用 `Exp(−δᵢ) R_BCi,nominalᵀ (X_B − p_BCi)`。右目先应用完整名义相对变换，之后旋转整条相机坐标向量。cam0 对该增量的导数为零。主双目的原始四维残差、相关像素噪声和鲁棒损失保留。辅助相机复用二维投影，计算位姿、点坐标、相机旋转的解析雅可比。
- **约束与退化**使用一次零均值高斯先验，每个分量限制在 ±min(3σ, 0.01 rad)。在每个求解图内分别检查每台相机，至少 8 个不同主点、3 帧、24 次跨相机观测，像素包围盒对角线至少 100 px。支持不足时该相机固定。上视独立时序点不能单独放开旋转，支持足够时同一相机的所有有效残差共用该增量。这些是当前 960×768 原型的支持门限，不能保证参数完全可观测。
- **作用范围**覆盖在线历史图和终局多视图 BA。每个历史窗口独立估计，求解阶段间沿用初值，重投影筛选使用新估计。陀螺试算不覆盖已经接受的估计。增量不回写标定文件，不修改前端匹配、滚动快门校正、短窗或地图的标定。这样可以避免在弱观测下把一个局部偏差永久带到后续时段。
- **诊断**在 `metric_history.csv` 和 `multiview.csv` 读取 `camN_active` 与 `camN_rx_rad / camN_ry_rad / camN_rz_rad`。在线统计只用 `status=optimized` 的行。`run.json` 记录非零先验值。频繁触及约束边界或不同记录不一致时，不应直接把增量当作新的物理标定。

从工程根目录用同一输入回放微调前后两组，`BASE` 和 `REFINED` 分别指定新的输出目录。

```bash
python3 scripts/run_auxiliary_ablation.py "$PREPARED/mav0" "$BASE" \
  --binary "$TIGER_VSLAM_BIN" --offset-ms -12.25 --modes stereo combined
python3 scripts/run_auxiliary_ablation.py "$PREPARED/mav0" "$REFINED" \
  --binary "$TIGER_VSLAM_BIN" --offset-ms -12.25 --modes stereo combined \
  --rig-rotation-sigma-deg 0.3
```

另一种用法是给上面的 `run_vislam_accuracy.sh` 命令增加 `--rig-rotation-sigma-deg 0.3`。0.3° 取自参考实现的起始先验，仅供实验。参见[微调对照及尺度分析](../benchmarks/isuit-rig-rotation.md)。

## 从此原型扩展到通用 VISLAM / VSLAM

当前入口限于原始图像、固定 cam0 到 IMU 外参和 `multiview_odometry` 的双目 VI。新增观测作用于在线公制历史图与终局多视图 BA。短窗、首帧初始化、主跟踪、关键帧触发、闭环检索、双目地图存档和 ROS 接口仍使用原来的主双目。上视无法单独接管跟踪。设备适配和算法扩展宜分三步进行。

1. **先统一观测和时钟。** 用相机编号索引模型、外参、时间偏移、行延时和掩码，以参考曝光建立可缺项的帧组。观测保存 `(frame_id, camera_id, local_track_id, pixel, capture_ns, noise)`，匹配只维护局部轨迹到全局点的映射。替换当前通过主像素重找点的过渡做法。保留老的整流双目快速路径，专门处理它的三维残差。
2. **再让所有相机参与定位。** 把当前的 `cam0/cam1 ↔ 辅助相机` 改成按实际共视范围配置的相机对图。每个相机都能产生图像轨迹、生成地图点和触发关键帧。近似共轴双目可用 LK，大夹角可在球面局部切平面上重采样后匹配。短窗和局部 BA 共用刚体重投影，边缘化只消费一次原始观测。纯视觉版本使用世界到机体的 SE(3) 位姿块，去掉速度、偏置和预积分，仍保留相机间的米制基线。无同时共视、纯旋转或极弱视差时应延迟米制初始化。
3. **最后接入持久地图与回环。** 给地图观测和描述子加相机编号和标定版本，去重键使用帧、相机与地图点。跨相机重定位使用带光心和方向的广义相机位姿求解，回环验证后只对一个刚体施加校正。旧地图以 cam0/cam1 读取，另设带相机表的新版本。验证多段运动、遮挡、掉帧、弱纹理、移动物体和相机退出后恢复，再评估是否改变默认配置。

标定问题单独做消融。相机小旋转的估计值需要在其他序列复核，尤其要检查多段运动中的一致性、视差和触及边界的情况。不要用待测动捕反求标定后在同一段宣称提升。
