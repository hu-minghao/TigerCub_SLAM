# 单目模式适配方案（参考 ORB_SLAM2）

本文分析 TigerCub SLAM 如何在同一套管线中支持单目和双目。下面先记录当前实现，后文保留早期设计与结果，便于追溯取舍。

## 当前实现与评估

| 环节 | 审查发现 | 当前处理 |
| --- | --- | --- |
| 输入与观测 | 实验入口依赖右相机文件和双目校正；左目 LK 还会构造视差初值 | 单目入口只读 `cam0`。针孔可使用去畸变图像，鱼眼使用原始图像和 KB4 标定。两者的左目因子均使用二维像素残差 |
| 初始化 | 首帧时间戳曾保存第二帧位姿和像素，中间帧被填入占位位姿 | 首选有较大视差、随后连续 6 帧仍有 PnP 支持的候选。找不到时可用标定直接估计本质矩阵，要求至少 65 个有效三角化点并通过后续 4 帧的跟踪验证。两张起始关键帧分别使用原时间戳和实测观测 |
| 跟踪与恢复 | 缓存可能继续使用局部 BA 更新前的位姿，第二轮位姿优化也可能让上一轮内点失效 | 从正式地图快照取上一帧，沿用左目 LK、运动预测、PnP 和重定位。针孔与鱼眼共用位姿细化及内点复核，第二轮内点数减少时保留通过检查的第一轮结果。单目投影补观测遵守搜索与观测预算 |
| 新点 | 两帧三角化后只写入当前帧观测；旧试验代码周期性扫描全图并覆盖点坐标 | 候选在前端用 LK 延续，局部地图用双目跨帧建点已有的左目几何例程检查视差、正深度、噪声归一化重投影及相对深度不确定度。可靠候选与两帧实测观测同时提交，局部 BA 负责后续优化 |
| 局部 BA | 固定两帧位姿仍可能缺少尺度约束，例如两帧绕同一光心旋转 | 全左目窗口要有共享观测、中心有足够分离的固定帧对。必要时增加一个尺度锚点。无法锚定则跳过本次求解。双目窗口按原度量约束处理 |
| 回环 | 单目在线原型求得 Sim3 后按 SE3 写回，丢失尺度。活动位姿与其地图点可能接受不同的修正，导致重投影内点减少 | 单目默认在线执行 Sim3 回环。回环线程使用同一地图快照验证几何并优化图，局部地图线程在帧边界检查跟踪支持后提交。双目使用原有的度量位姿图和双目几何 |
| 评估 | 单目拟合尺度后仍把 ATE 标为 SE3；缺少未初始化区间的覆盖说明 | `--mono` 输出 Sim3 ATE 和拟合尺度，明确报告没有位姿的初始化帧及序列覆盖。双目继续使用 SE3 和原精度阈值 |

共用的是帧调度、局部地图所有权、观测索引、位姿求解、局部 BA 以及词袋检索。相机数决定可用量测与新点产生方式。双目保留立体种子和右目一致性检查，单目用时序视差建点。早期独立单目管线和全图点重算原型保留在本地源码里供追溯，正常构建和执行均已脱离这两条路径。

### 运行与验证

```bash
./build/extras/tiger_vslam --euroc-dir "$MH01" --monocular \
  --output results/mh01_mono --max-frames 600 --no-gui
python3 scripts/evaluate_euroc.py "$MH01" results/mh01_mono/trajectory.csv \
  --mono --max-frames 600
```

`MH01` 指向完整 EuRoC 的 `mav0`。也可只提供 `cam0/data.csv`、`cam0/data/` 和 `cam0/sensor.yaml` 来运行建图。评估再单独读取真值。单目初始化报告在 `monocular_initialization.json`，它记录实际使用的两帧、三角化点数和后续跟踪支持。

配置 CMake 的 `VSLAM_EUROC_MAV0_DIR` 后，`extra_monocular_pipeline` 使用同一可执行文件检验 240 帧单目与双目。单目测试目录只链接 `cam0`，同时检查两帧初始化、轨迹时间戳、局部 BA 和多视图建点。

### 单目在线回环与写回时的跟踪保护

旧在线原型用三维匹配估计 Sim3，随后把变换压成 SE3，按刚体位姿图更新地图。普通帧位姿随最近关键帧传播，部分仍用于跟踪的点又随较早的观测帧移动。当回环涉及尺度或局部参考系变化时，同一个三维点在当前相机里的投影会偏离 LK 的实测位置。PnP 和后续位姿优化都依赖这些对应关系，内点过少就可能丢跟。

若地图点和相机中心接受同一个相似变换，点在修正后的相机坐标系里只会整体乘以同一尺度。针孔投影使用横纵坐标与深度的比值，因此该点的像素位置保持一致。只保护最后几帧仍可能破坏稍早的活动关键帧及其共视观测。局部 BA 随后使用完整活动窗口，这种不一致可能在写回数十帧后才表现为跟踪点减少。

1. 起始和后续关键帧进入同一个异步任务队列。回环线程用全图 ORB 词袋检索历史帧，各候选区域分别累计连续检索命中。
2. 局部地图线程在同一个快照中返回图中关键帧的位姿、两端点的地图版本以及有效观测点的相机坐标。回环几何用有地图观测的 ORB 计算 Sim3，检查三维误差及正反两个方向的像素重投影。
3. 回环线程固定第一张关键帧，联合优化平移、旋转和尺度。局部 BA 的活动关键帧组在图中共用同一个 Sim3 修正，组内原相对几何保持一致。展开所有关键帧后，复核新回环边及顺序边残差。
4. 局部地图线程在帧边界试算修正。活动窗口的相机及其中观测到的地图点一起传播尺度，并用最新地图复核回环相对变换及跟踪内点。通过后一次性更新位姿、地图点、重定位缓存和地图代次。拒绝时保留原地图，前端继续跟踪。

`global_loop_events.csv` 中，`scale` 是回环几何估计的相对尺度，`online_effect_frame` 是首个使用修正地图的输入帧。`correction_m` 在单目模式下以初始化后的地图尺度计量。配置完整 MH_01 数据路径后，`extra_monocular_online_loop` 会检查回环在跟踪期间写回，并核对初始化后轨迹连续有效。

在 EuRoC MH_01_easy 只读 `cam0` 的一次完整回放中，活动窗口保护版本在第 371、2,784、3,521 和 3,585 帧在线写回，分别有 31、17、16 和 17 个几何内点。最后一次写回后的 96 帧均有效。完整输入为 3,682 帧，得到 3,561 个有效位姿，剩下 121 帧处于初始化等待阶段。真值覆盖 3,538 个位姿，Sim3 对齐后的 ATE RMSE 为 5.03 cm，1 秒平移 RPE RMSE 为 1.57 cm。

### EuRoC MH_01_easy 实测

| 回放 | 评估口径 | ATE RMSE | 1 秒平移 RPE | 1 秒旋转 RPE |
| --- | --- | ---: | ---: | ---: |
| 单目，修改前的 600 帧 | 共有 477 个时间戳，Sim3 | 0.99 cm | 1.01 cm | 0.38° |
| 单目，修复输入、初始化与建点后的 600 帧 | 同一批时间戳，Sim3 | 0.46 cm | 0.65 cm | 0.14° |
| 单目，完整 3,682 帧，结束时的跟踪快照 | 真值覆盖 3,538 帧，Sim3 | 8.45 cm | 1.66 cm | 0.14° |
| 同一次完整单目回放，离线 Sim3 写回后 | 同一批时间戳，Sim3 | 3.73 cm | 1.63 cm | 0.14° |
| 双目，前 1,100 帧 | SE3，保持度量尺度 | 0.54 cm | 0.58 cm | 0.09° |

完整单目回放在第 122 帧建立第二张起始关键帧，93 个初始点中有 70 个延续通过后续验证。输出包含 3,561 个有效位姿，另外 121 张中间图像没有初始化位姿。离线回环写回时用了第 977 与 3,579 帧的匹配，共 26 个几何内点。结束时跟踪快照早于收尾阶段，和最终轨迹的差异包含收尾局部 BA 和 Sim3 写回。

### KITTI 00 的前向运动验证

只提供左相机，使用本质矩阵备用路径在第 4 帧初始化，得到 114 个点，其中 60 个通过后续验证。旧的固定默认间隔在第 18 帧丢跟，手动设为 2 后完成前 600 帧。启用自适应间隔后，直接使用默认配置也跑完了这 600 帧，输出 597 个有效位姿与 167 个关键帧，初始化之后的关键帧间隔为 2–6 帧。KITTI 这组只验证跟踪覆盖，未做真值精度对齐。EuRoC 前 600 帧的自适应回放也完成，初始化之后的关键帧间隔为 2–15 帧。

自适应策略下，默认设置完成 EuRoC 全部 3,682 帧，输出 3,561 个有效位姿和 483 个关键帧。未启用实验性离线回环，Sim3 对齐后的 ATE RMSE 为 4.34 cm。前 600 帧的 477 个共同时间戳上，固定间隔和自适应间隔的 ATE RMSE 分别为 0.46 cm 和 0.70 cm。

```bash
./build/extras/tiger_vslam --euroc-dir data/adapters/kitti00/mav0 \
  --monocular --max-frames 600 \
  --output results/kitti00_mono --no-gui
```

### 使用范围

- 单目入口支持去畸变针孔和原始 KB4 鱼眼图像，输出轨迹使用相对尺度。度量里程计、惯性、地图保存与复用尚未接入单目模式。
- 默认启用在线 Sim3 回环。可在单目命令前加 `VSLAM_ENABLE_MONO_SIM3_LOOP=1` 额外运行收尾离线 Sim3 试验，结果写入 `mono_sim3_loop.json`。
- 复用的两视图建点仍有数值量程和不确定度阈值。单目尺度来自初始化归一化，跨场景需评估阈值敏感性。当前主要验证 EuRoC，跨场景的精度和鲁棒性需另行测量。

### 原始鱼眼单目

用 `--monocular --image-mode raw` 读取 `cam0`，`sensor.yaml` 用 `distortion_model: equidistant` 指定 KB4。位姿、特征像素和重投影都以物理 `cam0` 为准。相机标定中的 `T_BS` 用于相机与机体坐标的转换。可选的 `cam0/exposure.csv` 沿用原始双目输入的线性曝光格式。

初始化在前向稳定的单位射线上求初始相对位姿，然后按原始像素对可用射线重新三角化并检查重投影。跟踪使用原始图像 LK 和相机模型位姿求解。后续建点复用跨关键帧射线三角化，局部 BA 复用二维相机模型因子，在线 Sim3 回环在两张原始鱼眼图像上复核重投影。图像边缘有效的射线由 KB4 模型判定。

在 corridor4 的门口，照明和曝光连续变化，旧地图点逐渐离开视野。未建图候选与已建图轨迹现在共用曝光补偿。前端只用通过位姿检查的观测限制新角点，并允许仍有有效位姿的稀疏帧提前请求建图。局部地图仍按通过三角化后的总观测数验收关键帧。单目回环用秒数及更短的近期关键帧窗口排除临近帧，结合共享点比例剔除强共视候选。

完整 corridor4 回放只读取 `cam0`。一次回放在第 93 帧初始化，处理全部 1,927 帧并连续输出 1,835 个有效位姿。期间写回 11 次在线回环，首次在第 251 帧生效，最后一次在第 1,899 帧生效。真值覆盖 1,834 个位姿，全局 Sim3 对齐后 ATE RMSE 为 1.06 m。配置 CMake 的 `VSLAM_TUMVI_MAV0_DIR` 后，可运行 `extra_fisheye_monocular_online_loop` 检查真实数据上的连续轨迹、局部 BA、跨帧建点和在线写回。

## 早期设计与实施记录

## 1. 现有架构与数据流

```
EuRoC mav0 / 图像文件夹
   └─ StereoSequence (cam0/cam1, 标定, 校正/鱼眼)
        └─ FrameTracker.Process
             ├─ StereoFrontend::Track        左目光流（时序）
             ├─ MatchStereo / PrepareSeeds   右目匹配 + 双目三角化（新点）
             ├─ StereoTemporalCycle           右目时序一致性
             ├─ StereoOptimizer::Track        PnP/重投影（双目因子）
             └─ DescribeTracking              质量/诊断
        └─ LocalMapping（异步）
             ├─ StereoSeed → Landmark        双目种子落图
             ├─ 局部 BA（StereoFactorFactory）多关键帧联合优化
             └─ 关键帧策略（近点/视差/时间）
        └─ Loop / PoseGraph / 收尾优化
        └─ Trajectory 输出与评估
```

关键类型：
- `Observation`：`pixel`（左）+ `right`/`right_y`（右）+ `binding`。`src/../include/tiger_vslam/euroc.h`
- `StereoObservationGeometry`：同时持有 left/right `ImageGeometry`，`kind()` 只区分 rectified / model-pixel。`observation_contract.h`
- `StereoFactorFactory::MakeCost`：始终构建双目残差（左 2 维 + 右 1/2 维）。`stereo_factor_factory.h`
- `StereoFrontend::MatchStereo/PrepareSeeds`：新点依赖右目视差三角化。`euroc.h`, `stereo_frontend.cpp`
- `FrameTracker`：`StereoLkPyramids`、`StereoTemporalCycle`、`RecentMapTracker` 均假设右目存在。`frame_tracker.cpp`
- `KeyframePolicy` / `StereoKeyframeInserter`：用近点、双目支持数作为插帧依据。

## 2. 单目的本质差异

1. **无右目深度**：新点不能靠一次双目视差三角化，只能靠多视图（关键帧对）三角化。
2. **尺度不可观**：初始化只能恢复到相似变换，需 Sim3 对齐或外部度量。
3. **初始化不同**：需要两视图 H/F + `recoverPose` + 三角化（ORB_SLAM2 `Initializer`），而不是第一帧即双目初始化。
4. **跟踪约束**：位姿只能由单目重投影（PnP）约束；右目一致性检查、双目种子、双目近点策略都要关闭或替换。
5. **回环**：现有回环几何依赖双目三角化/右目匹配，首版单目建议关闭。

## 3. 两种适配策略

### 方案 A：真正的单观测因子（长期推荐）
把 `right` 变为可选，新增 `StereoFactorKind::kMonocular`，`MakeCost` 只构建左目 2 维残差；`ObservationPublisher` 支持无右目；局部建图用多关键帧三角化生成种子；关键帧策略改用视差/跟踪率。改动面大但语义正确，后续可平滑支持单目回环与尺度先验。

### 方案 B：零基线复用（快速验证，推荐先做）
把 rig 配成 `cam1 = cam0`（baseline = 0）。此时：
- 双目残差中的右目项退化为左目项的重复约束，等价于单目重投影，**优化器/局部 BA 可直接复用**。
- 关闭 `stereo_temporal_cycle`、`MatchStereo` 与双目近点策略；新点改由关键帧两视图三角化提供。
- 用 `MonoInitializer` 在前两帧建立初始位姿与点，注入现有 map，随后沿用现有 PnP/BA/关键帧流水线。
- 回环首版关闭（零基线会让回环双目几何退化）。

方案 B 用最小改动换到“能跑、能量化”的单目结果；之后再把因子换成方案 A 获得正确语义。

## 4. 分阶段实施

### Phase 1（已完成）：单目初始化模块
- `include/tiger_vslam/mono_initializer.h`
- `src/frontend/mono_initializer.cpp`
- `tests/keyframe_mono_initializer_test.cpp`
- ORB 检测/匹配 + `findFundamentalMat`/`findHomography` RANSAC + `recoverPose`/`decomposeHomographyMat` + 三角化与重投影过滤；输出 `T_cam1_cam0`、内点 3D 点、视差角。合成测试通过（rot 0.12°、dir 2.8°）。

### Phase 2：输入与配置
- `StereoConfig` 增加 `bool monocular`（或 `enum class CameraMode`）。
- 新增 cam0-only 序列构造：复用 `StereoSequence`，`right = left` 或提供 `MonoSequence`；标定 rig 设 `baseline=0`、`T_cam1_cam0=I`。
- CLI：`--monocular`；`euRoC --image-mode rectified --monocular`。
- 校验：单目下强制关闭 `stereo_temporal_cycle`、回环、`multiview` 双目路径。

### Phase 3：引导（bootstrap）
- 在 `euroc_pipeline` 起始处，用前两帧（或首两关键帧）调用 `InitializeMonocular`。
- 成功：创建初始关键帧位姿（`frame0=I`，`frame1=T`），把 `points3d` 落为 `Landmark`，观测绑定到两帧。
- 失败：继续等下一帧，直到满足最小视差/内点。

### Phase 4：单目新点（替代双目种子）
- 在 `euroc_keyframe_mapping` 中新增单目分支：用当前关键帧与最近共视关键帧的 LK 轨迹对应，做两视图三角化（可复用 `local_mapping_cross_keyframe` 的 `TriangulateCrossKeyframe` 思路）。
- 产出 `StereoSeed`：`position` 为三角化点，`measurement` 用左目像素，`right` 置无效；配合零基线因子即可被现有落图/优化消费。
- 关键帧策略：用跟踪率 + 视差替代 `CountNear(seeds)`。

### Phase 5：跟踪与 BA
- `FrameTracker` 单目分支：只做左目 `Track` + `StereoOptimizer::Track`（零基线因子），跳过 `MatchStereo`、`StereoTemporalCycle`、`RecentMapTracker` 的双目匹配（或改为单目投影重观测）。
- 局部 BA 沿用 `StereoOptimizer::BundleLocal`；零基线保证右目项不引入额外深度约束。

### Phase 6：回环（后续）
- 先关闭；后续用单目词袋 + Sim3 位姿图（ORB_SLAM2 的 `Sim3Solver`/`OptimizeEssentialGraph` 思路）替换现有双目回环几何。

### Phase 7：评估
- `scripts/evaluate_euroc.py` 增加单目模式：ATE/RPE 用 Sim3（含尺度）对齐；或用 GT 尺度对齐后报告 ATE/RPE。
- 在 EuRoC MH_01 上跑短序列（如 600 帧）验证不丢跟、尺度对齐后 ATE 合理；再跑全序列。

## 5. 主要风险
- 单目初始化对纯旋转/低视差敏感：需等足够视差再初始化。
- 漂移与尺度：无 IMU 时尺度不可观，评估必须 Sim3；长序列漂移需回环/BA。
- 零基线复用会让回环、双目近点、时序右目检查失效，必须显式关闭，避免误用。

## 6. 验证标准（建议）
- 初始化：`MonoInitializer` 在 MH_01 前若干帧成功，三角化点数与视差合理。
- 跟踪：全序列无 `kLost`；轨迹连续。
- 精度：Sim3 对齐后 MH_01 ATE（cm 级）与 2s RPE，与双目结果对照。

## 7. 实施结果（单目 MVP）

已新增并接入：
- `include/tiger_vslam/mono_initializer.h`、`src/frontend/mono_initializer.cpp`：同时估计 F（本质矩阵 E=K^T F K）与 H，按转移误差分数比较选优，`recoverPose`/`decomposeHomographyMat` 后三角化。
- `include/tiger_vslam/mono_pipeline.h`、`src/pipeline/mono_pipeline.cpp`：初始化 → 左目 LK 跟踪 → PnP → 关键帧两视图三角化 → 输出；PnP/BA 复用现有 `StereoOptimizer`（零基线、`right=-1` 时第三残差恒 0，等价单目重投影）。
- CLI：`--monocular`（EuRoC cam0，尺度任意）。

验证（EuRoC MH_01_easy，Sim3 对齐，尺度不可观）：
- 前 600 帧：初始化于第 47 帧（fundamental，视差 4.28°，49 点）；120 关键帧 / 5134 点；**ATE RMSE 29.75 cm**，2s 平移 RPE 8.68 cm，旋转 RPE 1.50°。
- 整段：跟踪到第 3167 帧丢跟（无重定位），累计漂移明显（ATE ~6 m）。

已知限制 / 后续：
- 无回环与重定位；长序列漂移。下一步加单目词袋 + Sim3 位姿图。
- 联合单目 BA 受 7 自由度规范（尤其尺度）影响，默认关闭；`--ba-iterations N` 可开启实验（存在多线程非确定性）。
- 尺度需 Sim3 对齐评估；如需度量尺度需 IMU 或外部先验。

## 8. 统一管线集成方案（单目 / 双目，消除重复实现）

目标：同一套 `RunStereo` 管线支持双目与单目；`--monocular` 不再走独立的 `mono_pipeline`，而是改变输入/因子/种子/回环模式，复用现有跟踪、局部建图、局部 BA 与回环骨架。

### 8.1 复用基础（已有代码不改语义）
- `Observation.right = -1` 已是“无右目观测”：`Projection` 的第三残差恒 0，`BundleInlier` 只在 `right >= 0` 时加右目项。单目天然可用。
- `StereoOptimizer::Track`（PnP）与 `Bundle/BundleLocal`（Ceres）可原样复用；单目时 camera.baseline=0、right=-1 即可。
- `LocalMappingBackend`、`LocalMappingWorker`、`LocalBaScheduler`、回环检测/词袋索引均按 `StereoFrame/StereoSeed` 工作，单目只需改变种子的来源。
- `FrameTracker` 的 LK 左目时序跟踪（`StereoFrontend::Track`）与 `Relocalizer` 可直接复用。

### 8.2 需要新增/分支的点
1. **配置**：`StereoConfig` 增加 `enum class CameraMode { kStereo, kMono }`（或 bool monocular）。`ValidateStereoPipelineConfig` 在单目下强制关闭：`stereo_temporal_cycle`、双目 near 探针、双目分支的回环几何。
2. **输入**：为 `StereoSequence` 增加单目构造（只读 cam0；right 置为同一帧或空；rig baseline=0、`T_cam1_cam0=I`）。`--monocular` 仍走 `ProcessEuroc/RunLoggedStereo`。
3. **FrameTracker 单目分支**：跳过 `MatchStereo`、`StereoTemporalCycle`、`StereoAnchor`/`RecentMapTracker` 的双目匹配；只做左目 LK + `StereoOptimizer::Track`；观测 `right=-1`。
4. **种子**：`PrepareFrameCommit` 增加单目分支 `PrepareMonoSeeds`：在当前关键帧与上一关键帧之间，用 LK 轨迹对应做两视图三角化（复用 `TriangulateCrossKeyframe`/`stereo_triangulation` 的数学），产出 `StereoSeed{measurement(pixel,right=-1), position}`。这样现有 `LocalMappingBackend` 的种子校验/落图/BA 全部复用。
5. **Bootstrap**：主循环前，用 `MonoInitializer` 在 frame0 与首个视差≥3°的帧之间初始化；把该帧作为“初始化关键帧”提交，`seeds` 用初始化三角化点，`pose` 用 `T_cam1_cam0`；frame0 作为固定锚点。跳过普通 PnP 的首次建图。
6. **在线回环（单目）**：复用 `loop_bow` / `loop_place_index` / `global_loop_detector` 的候选检索；几何校验把双目三角化换成 **Sim3**（对匹配点做 3D-3D Umeyama/`estimateAffine3D` 估 s,R,t）；`StereoPoseGraph` 的边改为 Sim3（或先退化到 6DoF + 尺度锚定）。这是最后一步，先复用检测、后替换几何。
7. **移除** `src/pipeline/mono_pipeline.cpp` 与 `--monocular` 的独立分支，统一入口。

### 8.3 实施顺序
1. 配置/输入/FrameTracker 分支（可先只跑通 PnP 跟踪）。
2. 单目种子 + Bootstrap 接入 `LocalMappingBackend`（局部建图/局部 BA 复用）。
3. 单目回环：先禁用双目几何，复用检测 + Sim3 校验/位姿图。
4. 删除 `mono_pipeline`，`--monocular` 走同一 `RunStereo`；回归双目 MH_01 不受影响。

### 8.4 风险
- Bootstrap 与异步 `LocalMappingBackend` 的首次关键帧语义（frame0 固定锚点）需要小心，避免 `InsufficientKeyframeSupport`。
- 单目局部 BA 的 7 自由度规范（尺度）需要锚定；否则长序列漂移（已在 MVP 中观察到）。
- 单目回环必须是 Sim3，不能直接套双目几何。

## 9. 统一管线中单目不稳定的根因与稳健化路线

### 9.1 代码级根因（按影响排序）

1. **局部 BA 的单目规范/尺度不稳定**
   - `SolveWindowBundle` 仅把 `fixed_count = begin + 1` 个位姿设为常量，其余位姿和点一起优化；单目有 7 自由度不可观（尤其尺度），没有尺度先验/锚定。
   - `StereoOptimizer::Bundle` 传入 `right=-1` 后，`Projection` 第三残差恒 0，**等价单目 BA**，但没有尺度约束。
   - 现象：开启 BA 时在 ~80/100/281 帧丢跟，关闭 BA 可跑完；BA 前后位姿增量很小，但之后 PnP 失败。说明 BA 在窗口内做了“尺度/一致性漂移”，而当前保护只检查**尺度无关的重投影支持**，抓不到。

2. **单目新点初始化不稳健**
   - `PrepareMonoSeeds` 只在“当前关键帧 vs 上一关键帧”两点间三角化，基线短、深度噪声大。
   - 新特征用**固定默认深度 5m**反投影成种子，与真实深度不一致，产生大量边缘点；PnP 会被这些点拖垮。
   - 没有“逆深度候选点”生命周期（多帧观测到足够视差再转正），也没有单目多视图深度精化（现有 `local_multiview_refinement` 仍偏双目）。

3. **跟踪参考系与局部地图搜索不足**
   - `FrameTracker` 用 `snapshot.reference_frame`（上一个关键帧）的观测做 LK；双目有 `MatchStereo` 作为每帧安全网，单目去掉后，跨关键帧的大位移直接导致 LK 逐帧衰减（观测 276→45）。
   - `AnchorPatchTracker` 只精化“已存在观测”，不会把“当前没跟到的局部地图点”补回来；`RecentMapTracker` 的 snapshot 路径依赖 `MatchStereo`。我加的 `MonoLocalMapSearch` 缓解了，但仍以关键帧 anchor 为主，缺少运动模型与更广的局部地图投影。
   - 没有 ORB-SLAM2 的“上一帧运动模型 + TrackLocalMap + 重定位”组合。

4. **关键帧/地标生命周期仍按双目调参**
   - `StereoKeyframeInserter`/`EvaluateLandmarkQuality`/`StereoSupport` 用近点、视差/双目支持数；单目分支虽跳过部分条件，但跨关键帧建点（`cross_keyframe_landmarks` 默认开）与多视图路径仍假设双目几何，可能产生坏点。
   - 外点阈值、地标存活/剔除策略针对双目噪声，缺少按观测次数/深度不确定性的生命周期。

5. **无 Sim3 回环 / 无尺度锚定**
   - 现回环几何是双目；单目无 Sim3 闭环。600 帧出现 ATE 32cm 而 RPE 0.93cm，正是全局尺度/位姿漂移。

6. **非确定性放大不稳定**
   - 多线程 Ceres（`num_threads=2`）+ RANSAC + 异步局部 BA：同一配置有时 600 帧、有时 281 帧。地图质量边缘时，随机性决定成败。

### 9.2 稳健单目设计（同时提升双目/多目）

**A. 相机数无关的观测/因子层**
- `right=-1` 已支持；显式引入 `factor_kind = mono/stereo` 与“深度来源”(stereo/triangulated/prior)，BA 依来源加权；禁止用伪右目补偿。
- 单目因子只保留左目 2 维残差（已具备）。

**B. 跟踪：运动模型 + 帧间跟踪 + 局部地图投影（核心）**
- 用上两帧位姿做常速预测；LK/描述子从**上一帧**跟踪（而非上一个关键帧），大幅减小跨帧位移。
- 每帧把局部地图点（共视关键帧）投影到当前左图，做 patch/ORB 引导匹配，补观测后再 PnP；保留 `Relocalizer` 作为丢失恢复。
- 参考关键帧只用于地图/共视选择，不直接作为唯一跟踪源。此改动对双目/多目同样收益（降低对右目逐帧匹配的依赖）。

**C. 单目点生命周期：候选→转正**
- 新特征先作为**逆深度候选**（不立即进入 BA 的强约束），跨 ≥2 个关键帧、视差和重投影达标后再转正为 3D 点。
- 用 `local_multiview_refinement` 做单目多视图深度精化；按观测支持/深度方差剔除坏点。
- 移除“固定默认深度”作为长期点，只作为候选初值。

**D. 规范感知 BA**
- 固定**至少两个**关键帧（或固定首帧+尺度先验），避免尺度自由；优化后检查窗口尺度变化（点深度中位数比例）并拒绝异常解，而不只看重投影。
- 减小 BA 频率/窗口，固定单线程或确定性配置，降低 run-to-run 差异。
- 全局用 Sim3 位姿图。

**E. 统一关键帧策略**
- 用“跟踪内点率 + 视差 + 覆盖率 + 特征数”决策，与相机数无关；每个关键帧补足新特征。

**F. 单目回环**
- 复用检测/索引；几何用 3D-3D Umeyama/Sim3；位姿图 Sim3。

### 9.3 实施顺序（建议）
1. 规范感知 BA + 确定性（先消除最大不稳定源）。
2. 帧间运动模型 + 局部地图投影跟踪。
3. 逆深度候选点 + 单目多视图精化。
4. 关键帧/地标生命周期单目化；单目下关闭/改造跨关键帧双目路径。
5. Sim3 回环 + 重定位完善。
每步都在 MH_01 上多次运行（确定性回归）+ 双目回归。
