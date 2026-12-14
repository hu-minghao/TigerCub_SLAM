# TigerVSLAM 运行指南

观察普通帧定位、关键帧选择、地图扩充和局部 BA。

## 双目建图启动方式

按[快速开始](../../../README.md#快速开始)编译无界面版本，并按[数据准备说明](../../../data/README.md#euroc-mh_01_easy)解压 MH_01。以下命令从仓库根目录运行。

```bash
MH01="$PWD/results/datasets/MH_01_easy/mav0"
./build-headless/extras/tiger_vslam \
  --euroc-dir "$MH01" \
  --output results/extras/keyframe_mh01_latest \
  --image-mode rectified --stereo-cycle --no-gui --profile-frontend
```

使用[桌面构建](../../../README.md#数据集与-gui)时，执行 `build/extras/tiger_vslam` 并把 `--no-gui` 换成 `--gui`。程序启动后暂停，点击底部的「运行」开始。

单目和双目的在线建图使用同一个实时显示通道。SLAM 提交当前帧时发布画面和跟踪结果，约每 100 ms 附带一次有大小上限的轨迹与地图点采样。显示线程独立生成指标和绘制数据，落后时跳过旧画面。默认播放速度为「最快」，手动选择 `1×` 时按数据时间戳限速。暂停、单步和地图导出由用户控制。

GUI 与无窗口模式都在回环和局部 BA 排空后自动完成，随后可以保存最终轨迹和地图。

以下参数控制线程、检测工作量和地图导出。

| 参数 | 含义 | 默认 |
|---|---|---|
| `--frontend-threads N` | 前端 stereo/anchor 特征级并行线程数，1 = 旧串行 | 4 |
| `--backend-threads N` | 后台回环几何/查询并行线程数 | 2 |
| `--loop-features N` | 回环 ORB 特征预算 | 2000 |
| `--cross-keyframe-landmarks` / `--no-cross-keyframe-landmarks` | 允许局部地图在三个关键帧支持下新建地图点 | 常规双目建图开启 |
| `--async-correction-fast-path` / `--no-...` | 修正快速路径开关 | 开 |
| `--async-correction-targeted-observers` / `--no-...` | 只为本轮相关点建观测表 | 开 |
| `--map-vocabulary FILE` | 保存描述子地图时使用的 FBoW 词典 | 见下 |
| `--pose-every N` | 每隔 N 帧打印机体在地图坐标系下的位姿。0 关闭位姿打印 | 20 |

- 常规双目建图一定启动异步回环。程序启动前检查 FBoW 0.0.1 和有效词典。词典按
  `--loop-vocabulary FILE`、`VSLAM_LOOP_VOCABULARY`、当前目录下的 `data/vocabulary/orb_vocab.fbow` 的顺序选择。
- `--baseline` 重置前端优先级和部分运行选项，异步回环仍会启动。归档回放和已有长期地图定位分别使用各自的入口。
- `--backend-threads 2` 明显降低回环反馈延迟和 EOF 排空时间，但会与前端争用 CPU；若只关心前端
  延迟，可改成 `--backend-threads 1`。
- 异步回环的前后轨迹证据（`loops/<current>/before_graph.*`、`after_graph.*`）在排空后统一写出，
  不占用前端修正窗口。
- 固定 1 m 评价：

```bash
python3 scripts/evaluate_euroc_distance.py \
  "$MH01" \
  results/extras/keyframe_mh01_latest/trajectory.csv \
  --output results/extras/keyframe_mh01_latest/evaluation_1m.json
```

评价器在 0.5% 目标未达到时会返回非零；这属于目标未达，不是运行失败。

启用 `--joint-ba` 时的历史实测（MH_01 完整 3682 帧）：前端 mean 100.77 ms、
p95 224.04 ms；最终 1 m 平移/旋转 RPE 1.605240% / 0.146414°/m；progress
1.594552% / 0.161968°/m；8 条回环。该结果尚未达到 0.5% / 0.001°/m 目标，不能标为达标。
这些数据来自旧版收尾流程，适用于对应的历史配置。当前版本在排空异步回环和局部 BA 后导出轨迹。

### 跨关键帧建点

局部地图线程负责提取新双目候选并决定建点方式。完成初始化后，双目候选通过噪声归一化重投影检验且相对深度标准差低于 25% 时，直接作为双目点入图。其余候选保留左图像素供跨帧匹配，优先尝试补足这部分观测。第一帧使用原有的双目初始化流程。

如果候选帧原本达到 30 个观测，仅因筛掉弱双目点而跌破门槛，且仍有至少 15 个已有地图点跟踪和 22 个可靠观测，局部地图可接收该关键帧并尝试跨帧补点。22 个观测对应 30 个常规门槛减去 8 个跨帧建点名额。

局部地图为当前关键帧按共视程度选择近期候选帧，在未被地图点占用的像素上做双向 LK 匹配。建点要求时序基线至少达到双目相机基线、两条射线夹角大于 1°、两帧量测均通过重投影检查，且相对深度标准差不超过 15%。两帧三角化只产生候选位置。还需要在两帧之间的另一个关键帧上用 LK 找到实测像素，并通过第三视图重投影检查，局部地图才会把三个观测和一个新地图点一起写入。每个当前关键帧最多新建 8 个跨帧点。

LK 后若还有跨帧建点名额，局部地图最多尝试两个历史参考帧。在无地图点的区域提取 ORB，用双向汉明最近邻和比值检验匹配，并用中间关键帧的实际 ORB 观测做相同的三视图几何检查。LK 和 ORB 共用 8 点预算。

跨帧候选在局部地图子系统的后台任务上计算。正式帧提交无需等待该任务。地图线程只在结果就绪后用当前位姿复核，更新观测索引，并把新点补入对应关键帧的重定位描述子索引。后台队列满时保留关键帧图像供后续匹配。

`landmark_maintenance.csv` 记录弱双目候选和同步维护，`landmark_creation.csv` 记录后台计算耗时、写回帧号、LK 和 ORB 的实际建点数，以及在弱双目像素附近建立的跨帧点数。归档回放、已有长期地图定位和关键帧载荷回收模式默认关闭跨帧建点。`--baseline` 同样关闭该默认行为，可显式传入 `--cross-keyframe-landmarks` 覆盖。

EuRoC 对照命令、建点统计和延迟数据见 [跨关键帧建点实验](cross_keyframe_landmark_experiment.md)。

### 保存地图（GUI）

完整运行结束后，底部保存按钮启用；第一次点击会选择一个保存目录，两个按钮共用该目录：

- `保存位姿/点云`：写 `poses.tum`（全部帧 TUM）和 `points.pcd`（二进制 XYZ 点云）。
- `保存描述子地图`：写 `poses.tum`、`points.pcd`、`keyframes.bin`（每关键帧 ORB 描述子、
  point ID、位姿）、`bow.bin`（每关键帧 BoW）和 `meta.json`，该目录可单独作为地图包使用。
- 保存按钮在**暂停于帧边界**或完整结束后均可用；数据跑到一半暂停时保存的是
  当前已处理地图（不完整，不能作为完整序列结果）。第一次保存时选择一个目录，两个按钮共用。
- 目标目录已有同名文件时会先询问是否覆盖。
- 保存描述子地图默认使用
  `data/vocabulary/orb_vocab.fbow`。可用 `--map-vocabulary FILE` 或 `--loop-vocabulary FILE` 覆盖。词典缺失时保存按钮报错。
- 当前阶段只实现保存；加载地图并重定位在下一阶段实现。


## EuRoC 双目离线运行与验收

桌面实时调试使用 `--gui`，布局、特征时长色阶、运行控制和指标定义见
[运行时可视化说明](keyframe_runtime_visualization.md)。

本机完整验收数据与改动记录见 [MH_01_easy 验证报告](keyframe_mh01_validation.md)。
新的固定 1 m 目标、算法改进和完整对照见 [1 m 精度实验](keyframe_accuracy_1m.md)。
当前已验证方案尚未达到 `0.5% / 0.001°/m`，原有 1 s 指标通过不代表新目标通过。

真实数据的米制定位使用 `--euroc-dir`，传入 MH_01_easy 的 `mav0` 目录。
该入口按原始纳秒时间戳读取全部左右图像，不经过 ROS 回放队列，也不跳帧。
默认读取 cam0/cam1 图像及其标定，启用锚帧图像块对齐；`--imu` 另读取 imu0 原始测量。
定位算法不读取真值；`--gui` 的独立评价模块读取参考用于显示。
真值覆盖分成多个不连续区间时，三维视图在每段内按相同时间戳对齐参考线。ATE 和 RPE 继续使用全局统一对齐，跨区间的整体偏差仍会反映在精度结果里。

```bash
./build-headless/extras/tiger_vslam \
  --euroc-dir "$MH01" --output results/extras/keyframe_mh01 \
  --image-mode rectified --stereo-cycle --no-gui

python3 scripts/evaluate_euroc_distance.py \
  "$MH01" \
  results/extras/keyframe_mh01/trajectory.csv \
  --output results/extras/keyframe_mh01/evaluation_1m.json \
  --segments results/extras/keyframe_mh01/segments_1m.csv
```

评估依赖 NumPy、SciPy；绘图额外需要 Matplotlib。
未安装完整 ROS1 依赖时仍可构建双目离线入口；需要 ROS 时应先加载对应 ROS 环境。

矫正针孔模式使用完整双目标定校正图像，原始鱼眼模式使用 `--image-mode raw` 直接读取原图。两者
都依据相机标定初始化米制地图，通过亚像素 LK 连续跟踪、双目一致性检查和位姿精化估计相机运动。
关键帧局部 BA 同时优化位姿与三维点，并将窗口外已有观测作为固定边界约束。
失跟时检索历史关键帧描述子，通过几何验证恢复原地图中的位姿；恢复失败会报错退出。
序列结束后等待回环和局部 BA 排空，再输出最终地图和轨迹。
双目提供米制尺度。默认纯视觉路径使用锚帧 patch 重对齐和有界信息权重。`--imu` 开启惯性批量优化。
异步后端检索历史关键帧，独立验证双目回环约束，提交位姿图修正并尝试融合重复地图点。
详见 [异步双目回环](async_stereo_loop.md)。
所有路径均不使用真值做初始化、偏置估计、尺度拟合或补轨迹。

前端优先模式默认使用 250 个针孔目标特征或 160 个鱼眼目标特征。默认局部 BA 窗口为 10 个关键帧。原始鱼眼单目的局部 BA 迭代上限为 16，针孔单目和双目为 8。特征不足会提前插入关键帧。
支持 `--features`、`--keyframe-gap`、`--ba-window`、`--ba-iterations`。`--no-ba` 关闭局部 BA，`--global-iterations` 用于显式开启的光度或惯性实验。

可用 `--profile-frontend` 输出的 `frontend_stages.csv` 检查逐帧耗时。`--frontend-budget-ms` 是软预算，部分可选阶段会按剩余时间跳过，整帧 P95 仍需通过完整序列实测。

在 v0.0.2 评估主机上，以下单目限额完整跑通，并将前端 P95 压到 50 ms 内。按数据集添加到对应的无界面命令。EuRoC MH_01_easy 的 P95 为 37.81 ms，ATE RMSE 为 0.125 m。TUM VI corridor4 的 P95 为 45.95 ms，ATE RMSE 为 0.697 m，单目分段尺度漂移仍存在。KITTI 00 的单目默认配置 P95 为 41.50 ms。

```bash
# EuRoC MH_01_easy 单目
--tracking-max-observations 320 --tracking-local-candidates 350 \
  --tracking-local-additions 60 --frontend-budget-ms 38

# TUM VI corridor4 原始鱼眼单目
--tracking-max-observations 210 --tracking-local-candidates 180 \
  --tracking-local-additions 40 --frontend-budget-ms 35 --ba-iterations 8 \
  --ba-window 6 --local-ba-fixed-frames 4 --local-ba-max-observations 1800
```

原始鱼眼的时间光流从两帧图像的灰度分布估计亮度比例，无需逐帧曝光时间。左目已有地图点如果在常规 LK 中丢失，可用预测位姿的 KB4 投影作为初值，再以局部归一化相关和前后向检查确认对应。双目首次位姿求解失败时，前端可用通过左目光流的观测重新求解，并尝试从近期关键帧回收地图点。两种恢复都必须通过鱼眼位姿的几何验收，失败后才进入重定位。

单目和双目共享弱帧的角点补充与位姿恢复。已有观测少于 75 条且需要补点时，系统用局部对比度增强后的左图寻找更多候选。双目在原图完成亚像素细化、左右匹配和三角化。单目将新角点跨帧跟踪，积累视差后由局部地图三角化。双目开启跨关键帧建点时也保留一批未建图轨迹，局部地图优先利用它们在三个关键帧中的实测像素，再尝试独立的 LK 和 ORB 匹配。

弱跟踪时，单目和双目都可从近期地图点的图块回收左目观测。常规位姿求解失败时，可用运动预测或 PnP 候选收集临时观测，按实际相机模型做鲁棒位姿精修。输出位姿仍需通过原来的重投影门限，并且至少有 15 个内点。

单目模式中，`--keyframe-gap` 默认是以 20 Hz 为参考的间隔 5。系统按实际采样间隔换算，再根据共视特征的像素位移、相机转角和跟踪观测数调整最早申请插帧的时机。以 20 Hz 为例，常规最短间隔为 5 帧，快速运动且跟踪充足时为 4 帧，跟踪观测明显减少时可缩到 2 帧，慢速时可延长至 10 帧。提前插帧仍需与上一关键帧共享至少 30 个有效地图点，候选最终由局部地图验收。

单目和双目都可使用 `--lk-orb-check` 实验性校验跨帧外观。LK 通过前后向检查后，程序将当前左图 ORB 描述子与该轨迹首次可计算的描述子比较，汉明距离超过阈值时再比较上一帧。与上一帧外观连续的地图点正常参与位姿求解。两次比较均异常且可靠观测充足时，先用其余观测独立求位姿，再通过重投影复核这些观测。支撑不足时保留常规鲁棒求解和重定位。未建图的候选点在两次比较均异常时退出跟踪。

被拒绝的轨迹在当前图像的丢点区域触发角点重检测。单目新角点积累视差后再跨帧三角化，双目新角点优先参与关键帧左右匹配。`tracking_budget.csv` 记录比较数、首帧外观变化数、几何复核后保留数、剔除数和重检测数。该选项默认关闭。

默认阈值为 200，两次比较都至少有 201 个描述子位不同才判为外观突变。`--lk-orb-threshold` 可显式指定 0–256 范围内的值，首帧和上一帧比较共用该门限。实际使用的阈值保存在 `run.json`。

`--max-frames N` 仅供诊断，截断运行不能通过完整序列验收。

输出包含：

- `trajectory.csv`：全部有效帧的原始时间戳、物理 cam0 位姿、关键帧标记和恢复状态。
- `trajectory.tum`：同一相机轨迹的 TUM 格式，双目位置单位为米，单目使用地图相对单位，四元数顺序为 xyzw。
- `run.json`：运行完成标记、参数、帧数、地图规模和总耗时。
- `global_loop_events.csv`：记录回环候选、几何验证结果、修正和融合状态。
- `async_summary.json`：记录后台回环任务、应用修正数和排空耗时。
- `progress.csv`、`progress.tum`：尚未完成最终优化时的中间结果。

评估器要求轨迹时间戳与完整 cam0 清单逐帧一致，禁止通过删除失败帧获得通过结果；
失败或未完成运行的 manifest 也不能通过。MH_01_easy 共 3682 帧，真值只覆盖其中
3638 帧，前后各 22 帧仍须输出有效位姿，但不计入精度。
真值用 `T_WC = T_WB × T_BC` 转换到物理 cam0 坐标，位置线性插值、姿态球面插值。

新目标使用参考相机累计路程上所有重叠的精确 1 m 片段，完整 MH_01_easy 有 3555 段；
平移 RMSE 必须小于 0.5%，旋转 RMSE 必须小于 0.001°/m，并要求完整输出。
参考与估计使用统一图像时间戳及相同终点插值，具体口径见上面的 1 m 实验说明。

原有诊断使用所有重叠的固定 1 秒帧对，时间误差容限 1 ms；完整 MH_01_easy 应有
3618 个有效帧对。通过条件为平移 RPE RMSE < 0.02 m、旋转 RPE RMSE < 2°，
以及全部输入帧的有效位姿覆盖率 100%。不进行尺度修正。
报告另含逐帧 RPE、P95、最大误差、SE(3) 刚体对齐后的 ATE；门限针对 RMSE，
并不表示每个相对运动误差都小于门限。

可用 evo 独立复核，20 帧对应本数据集的 1 秒：

```bash
python3 scripts/evaluate_euroc.py \
  "$MH01" \
  results/extras/keyframe_mh01/trajectory.csv \
  --export-truth results/extras/keyframe_mh01/truth_camera.tum

evo_rpe tum results/extras/keyframe_mh01/truth_camera.tum \
  results/extras/keyframe_mh01/trajectory.tum -d 20 -u f --all_pairs -r trans_part
evo_rpe tum results/extras/keyframe_mh01/truth_camera.tum \
  results/extras/keyframe_mh01/trajectory.tum -d 20 -u f --all_pairs -r angle_deg
```

测试使用：

```bash
cmake -E chdir build-headless ctest --output-on-failure
```

上面的写法也兼容本机不支持 `ctest --test-dir` 的 CTest 3.16。
若要将真实序列加入 CTest，配置时额外传入
`-DVSLAM_EUROC_MAV0_DIR="$MH01"`，
再执行 `cmake -E chdir build-headless ctest -R extra_euroc_acceptance --output-on-failure`。
该原有 CTest 会先运行完整定位，再检查固定 1 s 门限及完整性。
新的 1 m 门限使用上述独立距离评价器，不将当前未达标结果标成通过。默认测试不依赖外部数据集。

## 仿真离线运行

按[桌面构建说明](../../../README.md#数据集与-gui)启用 `VSLAM_ENABLE_LEGACY`，并先运行 01 保存数据，再在工程根目录执行：

```bash
./build/extras/tiger_vslam
```

点击 `Next_frame` 逐帧处理，或点击 `Run_all` 连续处理。界面中可调整关键帧条件和局部 BA 窗口；黄色相机为关键帧，蓝色为普通帧。

结果位于 `results/extras/tiger_vslam/`。

## 可选 ROS 输入

使用 ROS 时，先加载自己的 ROS1 环境，再启用扩展构建。普通相机可用 `--ros` 启动；输入话题等设置见程序的 `--help`。

使用 EuRoC MH_01 时，将数据放在 `data/euroc/`。启动 ROS 主节点后，在一个终端运行：

```bash
./build/extras/tiger_vslam --ros --euroc-mh01 \
  --camera-calibration data/euroc/MH_01_easy/mav0/cam0/sensor.yaml \
  --output results/extras/tiger_vslam_euroc
```

另一个终端播放：

```bash
rosbag play --clock data/euroc/MH_01_easy.bag
```


### 观测像素噪声与统计内点门限

`--left-pixel-noise SU SV RHO` 和 `--right-pixel-noise SU SV RHO` 分别设置
左右相机的水平/垂直标准差与相关系数。标准差单位是**工作图像像素**：默认
rectified 模式使用矫正图坐标，raw 模式使用原始传感器坐标。默认参数均为
`1 1 0`；标准差必须为有限正数，相关系数必须满足 `abs(RHO)<1`。
`--inlier-confidence P` 设置联合 chi² 门限的置信度，默认 `.95`，范围为 `(0,1)`。
配置在读取数据集及创建输出目录之前验证。

例如在原有命令后追加：

```bash
--left-pixel-noise 1 1.5 0.2 --right-pixel-noise 2 2 0 --inlier-confidence 0.95
```

基础协方差是 `[[SU²,RHO*SU*SV],[RHO*SU*SV,SV²]]`。已有 patch `weight`
是平方根信息，因子中只乘一次；描述信息中的有效协方差为基础协方差除以
`weight²`。同一白化矩阵作用于残差和 Jacobian，Huber 核作用于白化后的联合残差。
单目、矫正双目、原始双目的统计自由度分别为 2、3、4。矫正双目仅使用右侧 `u`，
按其边缘方差计算信息，即使前端同时记录右侧 `v` 也不添加额外残差。

该配置覆盖主要 pose tracking（包括使用同一 optimizer 的重定位精化）、同步及后台
window BA、针孔 joint BA。OpenCV RANSAC 初值生成、IMU、光度残差、回环专用残差
以及可选 local-map refinement 保持原有约定。`--visual-sigma` 仍只控制 IMU 视觉残差。
`run.json` 记录噪声版本、配置、基础协方差、置信度及适用/排除阶段。

观测描述保留实际匹配坐标，同时可给出派生源图像坐标和单位视线、映射 Jacobian
与传播协方差；派生坐标共享原测量的信息，不作为独立观测再次加入优化。
修改像素或 patch 权重后再次描述会重新计算。只有右 `u` 时不伪造完整二维源图/
视线；派生映射失败时显式缺失，不影响有效工作像素参与优化。归档二进制格式未改变。
