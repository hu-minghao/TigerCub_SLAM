<p align="center">
  <img src="assets/tigercub-logo.png" alt="TigerCub SLAM logo" width="128">
</p>

<h1 align="center">TigerCub SLAM</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPLv3-blue.svg" alt="License: GPL-3.0"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg" alt="C++17">
  <img src="https://img.shields.io/badge/build-CMake-064F8C.svg" alt="CMake">
</p>

TigerCub SLAM 是一个基于传统多视图几何的视觉 SLAM 框架，支持矫正针孔和原始鱼眼相机的单目、双目建图，采用异步前后端架构：

- **前端**使用光流进行特征点追踪，并用图像观测估计相机位姿。
- **后端**异步执行局部 BA 与回环检测；序列结束后补检回环，只有在新增约束通过几何验证时才尝试联合优化关键帧位姿与地图点。

程序提供 Qt 桌面界面、无界面批处理、旧版仿真入口和可选 ROS1 定位入口。

当前版本为 **v0.0.2 · South China Tiger（华南虎）**。单目和双目共用弱帧补点与位姿恢复流程。EuRoC MH_01_easy、KITTI 00 和 TUM VI corridor4 的六组全序列结果见[版本评估报告](docs/benchmarks/v0.0.2-south-china-tiger/report.md)，MH_01_easy 与 VINS-Mono / VINS-Fusion（含/不含回环）及 OV 的精度对比见[跨系统轨迹对比](docs/benchmarks/mh01-vins-comparison/report.md)。

本仓库面向希望学习、评估或集成视觉 SLAM 的开发者。提交反馈或改进前可查看[贡献指南](CONTRIBUTING.md)。

双目建图通过 YAML 中的 `use_imu` 选择后端。`--config config/visual.yaml` 使用原有视觉优化，即使数据集包含 IMU。`--config config/vislam.yaml` 在带原始 IMU 的 EuRoC 双目输入上启用[视觉惯性联合滑窗](docs/design/online-vislam.md)和高频里程计。未传配置或惯性参数时默认纯视觉。随附短序列仅含图像和参考轨迹。

针孔与原始 KB4 鱼眼的单目、双目均可选择[多视图 VISLAM 精度配置](docs/design/vislam-multiview.md)。运行 `scripts/run_vislam_accuracy.sh --monocular --gui MAV0_DIR OUTPUT_DIR` 查看单目回放，双目去掉 `--monocular`。加上 `--online-only` 只运行在线估计。无界面整段评测去掉 `--gui`。两种方式默认按 IMU 时钟回放，异步更新历史图。查看[在线回环与实时性评测](docs/design/vislam-online-loops.md)了解纯视觉 Sim(3) / SE(3)、VI 重力对齐 4DoF 和 SE(3) 的选择及对照命令。

单目 VISLAM 的[前端、局部 BA 与遮挡恢复](docs/design/vi-frontend-coupling.md)及[五校 VIO 手册的工程对照与实测](docs/research/vio-handbook-integration.md)介绍了窗口选帧、零速更新和相对位姿协方差诊断。这里也保留了[手册原件](docs/research/五所高校VIO研究成果与工程实践手册.docx)。

**跨次定位与增量建图**支持单目和双目 VISLAM。用 `--vi-map FILE` 创建或加载一张重力对齐的地图。加载后先独立跑本次 VI，在旧图的几何和多帧确认通过后发布地图系 IMU 位姿。加载后默认开启 [L3 多帧三维配准](docs/benchmarks/vi-submap-20261228.md)，仅在单帧和多帧 2D–3D 定位都无解且没有歧义时尝试。可用 `--vi-map-l3 off` 做对照。加 `--vi-map-readonly` 只定位。允许更新时，正常结束并通过复核才会替换旧图，保留 `.prev`。参见[设计与完整命令](docs/design/vislam-persistent-map.md)及[重定位实验](docs/benchmarks/vi-map-20261228.md)。

## 快速开始

观看 [TigerCub SLAM 项目解说视频（哔哩哔哩）](https://www.bilibili.com/video/BV1MXkYzNEXS/?vd_source=2fef83441356049d855bb45b76cbf3a4)。

克隆后从仓库根目录执行以下命令。示例使用 Ubuntu 22.04（x86-64）和仓库随附的 EuRoC 双目短序列。

### 1. 安装依赖并编译

```bash
sudo apt update
sudo apt install -y build-essential cmake git ca-certificates python3 \
  libeigen3-dev libopencv-dev libceres-dev libyaml-cpp-dev

CMAKE_BUILD_PARALLEL_LEVEL=2 bash scripts/install_fbow.sh "$PWD/_deps/fbow"
```

**一键编译。** 仓库提供 `scripts/build_all.sh`，自动完成 FBoW 编译、CMake 配置与构建，默认同时生成桌面版和无界面版：

```bash
bash scripts/build_all.sh                  # 桌面版 build/ + 无界面版 build-headless/
bash scripts/build_all.sh --install-deps   # 顺带用 apt 安装系统依赖
bash scripts/build_all.sh --gui -j8        # 只构建桌面版
bash scripts/build_all.sh --headless --clean  # 干净重建无界面版
```

`bash scripts/build_all.sh --help` 可查看全部选项。下面是手动分步命令，便于按需裁剪。

#### 桌面构建

想实时观看图像追踪和三维轨迹时，选择桌面构建。

```bash
sudo apt install -y qtbase5-dev libopencv-contrib-dev libfreetype-dev libharfbuzz-dev
cmake -S . -B build -DCMAKE_PREFIX_PATH="$PWD/_deps/fbow" \
  -DBUILD_TESTING=OFF -DVSLAM_ENABLE_QT_GUI=ON \
  -DVSLAM_ENABLE_LEGACY=OFF -DVSLAM_ENABLE_ROS=OFF
cmake --build build --target tiger_vslam -j2
```

#### 无界面构建

需要在服务器运行或只导出轨迹时，选择无界面构建。

```bash
cmake -S . -B build-headless -DCMAKE_PREFIX_PATH="$PWD/_deps/fbow" \
  -DBUILD_TESTING=OFF -DVSLAM_ENABLE_QT_GUI=OFF \
  -DVSLAM_ENABLE_LEGACY=OFF -DVSLAM_ENABLE_ROS=OFF -DVSLAM_ENABLE_FBOW=ON
cmake --build build-headless --target tiger_vslam -j2
```

### 2. 跑出第一条轨迹

`data/demo/euroc_mh01/mav0` 随仓库提供，从 EuRoC MH_01_easy 截取约 6 秒、120 对同步双目图像。完成[桌面构建](#桌面构建)后直接运行，窗口会打开并自动播放。

```bash
./build/extras/tiger_vslam \
  --euroc-dir data/demo/euroc_mh01/mav0 --output results/mh01_gui_demo \
  --image-mode rectified --stereo-cycle --gui --autoplay
```

窗口左侧实时显示特征追踪和双目匹配，中间面板显示三维轨迹与稀疏地图。按空格暂停或继续；三维面板可用鼠标旋转缩放，右栏的「参考」开关显示真值轨迹。这段短序列在本工程上的 ATE 约为 **3 毫米**。

把 `--gui --autoplay` 换成 `--no-gui` 即可无窗口运行，轨迹写入 `results/mh01_gui_demo/trajectory.tum`。随附 EuRoC 样例用于非商业演示，数据来源和重新提取命令见[数据准备说明](data/README.md#euroc-qt-演示短序列)。

### 3. 运行完整真实数据

按[数据准备说明](data/README.md)下载并解压完整序列，再到[数据集与 GUI](#数据集与-gui)选择 EuRoC MH_01_easy、KITTI 00 或 TUM VI corridor4 的单目或双目命令。单目初始化需要相机运动产生足够视差，建议使用完整序列。

## 运行演示

下面的动图来自本工程 Qt 界面的实际运行录制。点击可查看对应完整 MP4。

<p align="center">
  <img src="assets/demo_mh01.gif" alt="EuRoC MH_01 矫正针孔双目运行演示" width="820">
</p>
<p align="center"><em>矫正针孔双目 · EuRoC MH_01</em> · <a href="assets/demo_mh01.mp4">完整视频</a></p>

<p align="center">
  <img src="assets/demo_corridor4.gif" alt="TUM VI corridor4 原始鱼眼双目运行演示" width="820">
</p>
<p align="center"><em>原始鱼眼双目 · TUM VI corridor4</em> · <a href="assets/demo_corridor4.mp4">完整视频</a></p>

## 精度

查看 [2026-12-26 VISLAM 全序列测试总报告](docs/benchmarks/vislam-2026-12-26/report.md)、[离线合订版](docs/benchmarks/vislam-2026-12-26/report.html)和[合并版单目 VI 可视化命令](docs/benchmarks/vislam-2026-12-26/mono-vi-gui.md)。

单目视觉惯性的七条全序列对照见 [7ed5b27 单目 VIO 经验报告](docs/benchmarks/mono-vio-7ed5b27/report.md)。报告分别列出在线与终局误差、初始化时刻、逐帧耗时、失跟记录，以及相机外参和时间偏移的估计结果。

ISuit-V3 单目和双目鱼眼可按 [WorldCode 指南](docs/getting-started/worldcode.md)准备带曝光时刻的输入，使用陀螺仪逐行校正、动态射线过滤和[单目快速启动](docs/getting-started/mono-vio-startup.md)。[合并评审](docs/design/worldcode-integration.md)区分新增能力和主线改动，也说明了对 KITTI、GNSS 及全局快门的保护。参阅[合并前后实测](docs/benchmarks/worldcode-merge/report.md)，查看真实录包、模拟逐行曝光、动态遮挡和全局快门对照。启用 `--track-outliers` 前可查看[强纹理移动前景专项复测](docs/benchmarks/worldcode-merge/foreground.md)，了解单目、双目的稳定性与代价。

以下结果由本工程 GUI 输出的 `runtime_evaluation.json` 统计。RPE 使用 2 秒帧对的平移/旋转 RMSE；ATE 为轨迹位置误差，真值只参与评估，不进入估计器。

| 数据集 | 相机模型 | 帧数 | ATE | 平移 RPE | 旋转 RPE |
| --- | --- | --- | --- | --- | --- |
| EuRoC MH_01_easy | 矫正针孔双目 | 3682 | 2.06 cm | 1.85 cm | 0.12° |
| KITTI 00 | 矫正针孔双目 | 4541 | 2.15 m | —¹ | —¹ |

¹ KITTI 00 预设在该次运行中没有形成有效的 2 秒真值帧对，因此只报告 ATE。TUM VI corridor4 的真值仅覆盖部分轨迹段，未列入整体精度对比。

## 数据集与 GUI

以下命令从本工程根目录运行。EuRoC 直接读取解压后的 `mav0`。KITTI 00 和 TUM VI corridor4 使用仓库内的适配元数据，需先按[数据准备说明](data/README.md)接入图像目录。

`--monocular` 只读取 `cam0` 的图像与标定，双目命令同时读取 `cam0` 和 `cam1`。算法结果写入各命令的 `--output` 目录，轨迹文件为 `trajectory.tum` 和 `trajectory.csv`。示例使用同一个[桌面构建](#桌面构建)运行两种界面模式。使用[无界面构建](#无界面构建)时，把无界面命令中的 `./build/extras/tiger_vslam` 改成 `./build-headless/extras/tiger_vslam`。

旧版仿真可通过 `-DVSLAM_ENABLE_LEGACY=ON` 构建，需要另装 Pangolin 和 OpenGL。任何自定义依赖前缀都可以通过 `CMAKE_PREFIX_PATH` 传给 CMake。常规双目建图需要 FBoW 0.0.1，且该包须导出 `fbow::fbow` 目标。安装脚本固定使用 [OpenVSLAM-Community/FBoW](https://github.com/OpenVSLAM-Community/FBoW)。

### EuRoC MH_01 · 矫正针孔

按实际解压位置设置 `MH01`。下面使用[数据准备说明](data/README.md#euroc-mh_01_easy)中的示例目录。

```bash
MH01="$PWD/results/datasets/MH_01_easy/mav0"
```

**无界面批处理**

```bash
# 单目
./build/extras/tiger_vslam \
  --euroc-dir "$MH01" --monocular --image-mode rectified \
  --output results/mh01_mono --no-gui

# 双目
./build/extras/tiger_vslam \
  --euroc-dir "$MH01" --image-mode rectified --stereo-cycle \
  --output results/mh01_stereo --no-gui
```

**Qt 实时可视化**

```bash
# 单目
./build/extras/tiger_vslam \
  --euroc-dir "$MH01" --monocular --image-mode rectified \
  --output results/mh01_mono_gui --gui --autoplay

# 双目
./build/extras/tiger_vslam \
  --euroc-dir "$MH01" --image-mode rectified --stereo-cycle \
  --output results/mh01_stereo_gui --gui --autoplay
```

### 苏州 ROS 1 录包 · 针孔单目 VI

从[苏州单目 VI 设计与实测汇总（2026-12-27）](docs/benchmarks/suzhou-mono-vi-2026-12-27/README.md)查看起步尺度、地图重测和空间选帧各阶段的效果，以及六次完整回放的 RTK 精度、终局优化、可视化停顿和复核命令。

两段 `suzhou_vins*_image.bag` 可以直接用 [VINS-Fusion 配置启动](docs/getting-started/dataset-commands.md#苏州单目-vi)。首次运行会创建时间戳和文件偏移索引，保留原始录包。参见[起步标定、全程验证和回环修正量](docs/benchmarks/suzhou-mono-vi-2026-12-27/report.md)。

外部 RTK 轨迹可通过 `--rtk-reference` 叠加到三维视图并独立计分。参见[两包开关回环及终局优化的 RTK 对照](docs/benchmarks/suzhou-mono-vi-2026-12-27/rtk.md)和[第 1000 帧的局部地图、选帧与里程计](docs/design/mono-vi-local-map.md)。

静止起步并启用地面约束的单目 VI 默认重测已有长轨迹，并主动投影寻找漏跟的成熟地图点。用 `--no-mono-map-matching` 关闭这两项，其他单目 VI 可用 `--mono-map-matching` 开启。参见[在线与终局精度、轨迹差异和前端耗时](docs/benchmarks/suzhou-mono-vi-2026-12-27/frontend.md)。

启用成熟点重匹配时，跟踪快照默认按共视和空间基线补充关键帧。用 `--no-spatial-keyframes` 单独恢复按时间补帧，保留成熟点重匹配和短窗保护帧对。其他在线 VI 模式可用 `--spatial-keyframes` 单独启用选帧。参见[快照选帧规则](docs/design/mono-vi-local-map.md#共视与空间基线怎样补帧)和[苏州两包的选帧对照](docs/benchmarks/suzhou-mono-vi-2026-12-27/spatial.md)。

### KITTI 00 · 矫正针孔

**单目 VISLAM（完整车载模式）**

先按[数据准备说明](data/README.md#kitti-00-单目-vio)接入左图、原始 OXTS 和相机到 IMU 的标定。完整模式只用左图和 IMU，默认开启重力系短窗、异步多视图历史图、4DoF 回环和分段终局优化。

```bash
./scripts/run_vislam_accuracy.sh --kitti00-vislam --monocular --gui \
  results/datasets/kitti00-vio/mav0 "results/kitti00-vislam-$(date +%Y%m%d-%H%M%S)"
```

去掉 `--gui` 可无界面运行。加 `--online-only` 跳过终局优化，加 `--loop-model off` 关闭在线回环。匀速或匀加速直行缺少尺度激励时，程序等待可观测运动再发布米制位姿。IMU 断流时保留视觉跟踪和局部 BA。详见[车载配置和评测命令](docs/getting-started/dataset-commands.md#kitti-00)与[单目全序列报告](docs/benchmarks/vehicle-vi-2026-12-26/report.md)。

**单目 VIO（原有轻量模式）**

保留原有短窗配置，只发布在线结果，关闭历史图、回环和终局优化。

```bash
./scripts/run_vislam_accuracy.sh --kitti00-vio --gui \
  results/datasets/kitti00-vio/mav0 "results/kitti00-vio-$(date +%Y%m%d-%H%M%S)"
```

**单目或双目 VIO 加 GNSS 全局定位**

准备好 [gnss0](data/README.md#kitti-00-可选-gnss) 后，增加 `--gvins`。程序从 `gnss0/sensor.yaml` 选择位置解或逐星观测。底图和轨迹共用三维视图。默认优先使用本地 `map.geojson`，缺图时会向 OpenStreetMap 请求当前视野的瓦片。希望禁止联网时加 `--gnss-map offline`。

绿色 **GVINS** 轨迹表示融合后的机体位置。对齐后勾选 **原始 GNSS** 可叠加蓝色接收机位置解。右侧显示接收机信号质量，鼠标悬停查看测量细节。KITTI 00 使用 OXTS 组合导航解，默认关闭视觉回环。参见[各轨迹来源和回环使用建议](docs/design/gnss-visual-inertial.md#怎样看-gvins-和接收机观测)。

```bash
./scripts/run_vislam_accuracy.sh --kitti00-vio --gui --gvins --gnss-joint \
  results/datasets/kitti00-vio/mav0 "results/kitti00-gvins-$(date +%Y%m%d-%H%M%S)"

./scripts/run_vislam_accuracy.sh --kitti00-vio --stereo --gui --gvins --gnss-joint \
  results/datasets/kitti00-vio/mav0 "results/kitti00-stereo-gvins-$(date +%Y%m%d-%H%M%S)"
```

KITTI 默认单目。使用双目前先[补齐右图](data/README.md#kitti-00-双目-vio)。`--gnss-joint` 将筛选后的 GNSS 观测加入主 VI 滑窗，与像素和预积分共同更新导航状态、地图点和边缘化先验。单目位置解还会检查分段尺度。去掉 `--gnss-joint` 则仅使用接收机全局图，本地 VIO 保持独立。

两种相机模式均可用 `--estimate-gnss-extrinsic` 在线标定三维天线杆臂，或用 `--fixed-gnss-extrinsic` 固定。KITTI 已输出导航单元位置，建议使用默认的固定零杆臂。详见[可观测性与参数](docs/design/gnss-visual-inertial.md#天线杆臂标定)。

轨迹视图按标定显示单目 C0、双目 C0/C1 及其基线。VI 模式还显示相机与 IMU 的连接，取消“放大外参”可查看真实间距。详见[全局定位、接收机接口和三维显示](docs/design/gnss-visual-inertial.md)。

下列纯视觉命令继续使用原来的图像适配目录。

**无界面批处理**

```bash
# 单目
./build/extras/tiger_vslam \
  --euroc-dir data/adapters/kitti00/mav0 --monocular --image-mode rectified \
  --output results/kitti00_mono --no-gui

# 双目
./build/extras/tiger_vslam \
  --euroc-dir data/adapters/kitti00/mav0 --image-mode rectified --stereo-cycle \
  --output results/kitti00_stereo --no-gui
```

**Qt 实时可视化**

```bash
# 单目
./build/extras/tiger_vslam \
  --euroc-dir data/adapters/kitti00/mav0 --monocular --image-mode rectified \
  --output results/kitti00_mono_gui --gui --autoplay

# 双目
./build/extras/tiger_vslam \
  --euroc-dir data/adapters/kitti00/mav0 --image-mode rectified --stereo-cycle \
  --output results/kitti00_stereo_gui --gui --autoplay
```

### TUM VI corridor4 · 原始鱼眼

`--image-mode raw` 使用原始鱼眼图像。标定中的 `distortion_model: equidistant` 和四个畸变系数用于 KB4 投影与反投影。

**双目鱼眼 VISLAM** 可用下方命令启动。脚本自动识别 KB4 标定，启用 10 Hz 视觉惯性联合滑窗，三维视图同步显示 IMU 机体系里程计。另见[无界面命令与实测](docs/design/online-vislam.md#原始双目鱼眼)和[自有双目与 IMU 数据](docs/getting-started/own-stereo-data.md#4-接入双目视觉惯性估计)。

```bash
./scripts/run_vislam_gui.sh data/adapters/tumvi_corridor4/mav0
```

**鱼眼单目与双目多视图 VISLAM** 共用短窗 VIBA、局部 BA 的像素关联、历史图和逐包 IMU 里程计。精度配置默认在序列结束后再做全程联合优化，使用 `--online-only` 可跳过这一步。去掉 `--gui` 即可无界面运行。[鱼眼相机模型与重访约束](docs/design/vislam-multiview.md#原始鱼眼模型)

```bash
MAV0=data/adapters/tumvi_corridor4/mav0
scripts/run_vislam_accuracy.sh --monocular --gui "$MAV0" results/corridor4-vi-mono
scripts/run_vislam_accuracy.sh --gui "$MAV0" results/corridor4-vi-stereo
```

也可直接适配已解压的 [TUM VI 标定版](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) `512_16` 序列。以 Room1 为例，目标目录需尚未创建，原始图像保留在下载目录中。

```bash
SRC="$HOME/data/dataset-room1_512_16/mav0"
MAV0=results/room1-adapter/mav0
python3 scripts/prepare_tumvi_mav0.py "$SRC" "$MAV0"
scripts/run_vislam_accuracy.sh --monocular "$MAV0" results/room1-vi-mono
scripts/run_vislam_accuracy.sh "$MAV0" results/room1-vi-stereo
```

**纯视觉无界面批处理**

```bash
# 单目
./build/extras/tiger_vslam \
  --euroc-dir data/adapters/tumvi_corridor4/mav0 --monocular --image-mode raw \
  --output results/corridor4_mono --no-gui

# 双目
./build/extras/tiger_vslam \
  --euroc-dir data/adapters/tumvi_corridor4/mav0 --image-mode raw \
  --anchor-tracking --stereo-cycle --output results/corridor4_stereo --no-gui
```

**Qt 实时可视化**

```bash
# 单目
./build/extras/tiger_vslam \
  --euroc-dir data/adapters/tumvi_corridor4/mav0 --monocular --image-mode raw \
  --output results/corridor4_mono_gui --gui --autoplay

# 双目
./build/extras/tiger_vslam \
  --euroc-dir data/adapters/tumvi_corridor4/mav0 --image-mode raw \
  --anchor-tracking --stereo-cycle --output results/corridor4_stereo_gui --gui --autoplay
```

### 播放与评估

桌面命令使用 `--autoplay` 打开窗口后自动播放。按空格可暂停和继续。去掉 `--autoplay` 可在窗口打开后手动开始。三维面板的「参考」开关控制真值轨迹显示，右上角「适配视图」会退出跟随模式并适配整段轨迹。右栏显示位姿质量、局部 BA 负载、前端等待和收尾回环优化前后的精度变化。真值只用于可视化和评估。

双目可加 `--max-frames 120` 检查安装和数据路径。单目短测建议从 `--max-frames 600` 开始，以给初始化留出足够视差。追加 `--profile-frontend` 可记录分阶段耗时。常规双目建图启动时按 `--loop-vocabulary FILE`、环境变量 `VSLAM_LOOP_VOCABULARY`、相对路径 `data/vocabulary/orb_vocab.fbow` 的顺序查找词典。从其他工作目录启动时，可显式传入词典的绝对路径。

单目轨迹使用相对尺度，初始化前没有位姿的帧不会写入轨迹。单目默认启用在线 Sim3 回环，`global_loop_events.csv` 记录候选拒绝原因、接受的尺度和在线写回帧号。下面以 EuRoC 单目为例做 Sim3 对齐评估。若运行时限制了帧数，评估也加上相同的 `--max-frames`。详见[单目与双目共用架构评估](docs/design/monocular-adaptation.md)。

TUM VI corridor4 的评估只使用 `coverage.csv` 标出的真值区间。`scale_by_reference_segment` 报告各区间的拟合尺度，可用于检查相对尺度是否随轨迹发生变化。

```bash
python3 scripts/evaluate_euroc.py "$MH01" results/mh01_mono/trajectory.csv --mono
```

## 运行自己的双目数据

准备同步的左、右图像，给同一时刻的两张图起相同的文件名。准备与图像分辨率和镜头模型一致的双目标定，以及一份纳秒时间戳表。固定帧率的序列也可以直接传实际帧率。

```bash
./build/extras/tiger_vslam \
  --calibration /path/to/stereo.yaml \
  --left-dir /path/to/left --right-dir /path/to/right \
  --timestamps /path/to/stereo.csv --output results/my_stereo \
  --max-frames 120 --stereo-cycle --gui --autoplay
```

无界面运行使用 `build-headless/extras/tiger_vslam`，把 `--gui --autoplay` 换成 `--no-gui`。[自有双目数据指南](docs/getting-started/own-stereo-data.md)有目录示例、时间戳 CSV、标定 YAML 模板，以及针孔与鱼眼的运行设置。

## ROS1 双目 bag 与 RViz

```bash
source /opt/ros/noetic/setup.bash
cmake -S . -B build-ros -DCMAKE_PREFIX_PATH="$PWD/_deps/fbow;/opt/ros/noetic" \
  -DBUILD_TESTING=OFF -DVSLAM_ENABLE_ROS=ON -DVSLAM_ENABLE_QT_GUI=OFF \
  -DVSLAM_ENABLE_LEGACY=OFF
cmake --build build-ros --target tiger_vslam_ros -j4
source build-ros/devel/setup.bash
export ROS_PACKAGE_PATH="$PWD:$ROS_PACKAGE_PATH"
roslaunch tiger_vslam tiger_vslam_bag.launch \
  bag:=/path/to/MH_01_easy.bag calibration:="$PWD/config/mh01_stereo.yaml" \
  output:="$PWD/results/mh01_bag"
```

节点从 bag 中读取左右图像，使用图像消息头时间配对。默认主题为 `/cam0/image_raw` 和 `/cam1/image_raw`，可通过 `left_topic:=…`、`right_topic:=…` 修改。同步容差默认为零，可用 `sync_tolerance_ms:=…` 设置。RViz 显示地图位姿、轨迹、点云和 TF，可加 `rviz:=false` 做无窗口回放。使用 `playback_rate:=0` 取消回放限速，`max_frames:=40` 可作短序列检查。`VSLAM_ENABLE_RVIZ=OFF` 可省去 RViz 配置安装，此时运行时传 `rviz:=false`。

RViz 预设还会显示当前相机视锥、三路诊断图像和已接受的回环连线。

| ROS 话题 | 显示 |
| --- | --- |
| `/tiger_vslam/feature_tracking` | 当前左图特征和短尾迹。白圈表示新点，叉号表示被拒绝的候选，灰圈表示失跟前位置 |
| `/tiger_vslam/stereo_matches` | 同帧左图与右图之间的实际匹配点和连线，鱼眼保留实际的右图纵坐标 |
| `/tiger_vslam/loop_matches` | 历史和当前关键帧的几何内点、验收阶段与内点数 |
| `/tiger_vslam/camera_frustum` | 物理左相机的视锥，前框左上的小方形标出图像朝向 |
| `/tiger_vslam/loop_edges` | 三维地图上已接受的回环关键帧连线 |

追踪和双目诊断图像默认最多发布 10 Hz，可用 `image_rate:=5` 调整。回环图在产生带匹配像素的事件时更新。加 `publish_images:=false` 可关闭三路图像，同时保留轨迹、点云和回环连线。

### KITTI 00 · ROS1

在加载同一 ROS1 构建环境后，用 KITTI 00 预设启动。

```bash
roslaunch tiger_vslam tiger_vslam_kitti00.launch \
  bag:=/path/to/kitti_00.bag output:="$PWD/results/kitti00_bag"
```

预设使用 `/camera/left/image_raw` 和 `/camera/right/image_raw`，以及 [KITTI 00 左右灰度相机标定](config/kitti00_stereo.yaml)。输出位姿以物理左相机为机体参考系。RViz 使用上述通用预设，可照常显示诊断图像和地图。其他序列可用通用启动文件，传入该序列对应的标定和话题。

若 `kitti_00.bag` 的第一对图像记录时间为 0，Noetic C++ rosbag 读取器会跳过它，此时该示例 bag 从 0.103735900 s 开始处理，共得到 4540 对图像。其余图像保留原始消息头时间戳。可用 `max_frames:=120 rviz:=false playback_rate:=0` 做无界面短测。

## Docker

仓库根目录提供 `Dockerfile`，镜像内已编译 TigerCub SLAM、FBoW、Qt 界面及运行依赖，可直接挂载数据集运行。

```bash
docker build -t tiger-vslam .
```

设置 `MH01` 为包含 `mav0` 的序列目录。数据集以只读方式挂载，输出写入宿主机的 `results/`。

```bash
MH01=/path/to/MH_01_easy
mkdir -p results
docker run --rm \
  -v "$MH01:/data/MH_01_easy:ro" \
  -v "$PWD/results:/results" \
  tiger-vslam \
  --euroc-dir /data/MH_01_easy/mav0 \
  --output /results/mh01 --image-mode rectified --stereo-cycle --max-frames 120 --no-gui
```

原始鱼眼运行使用解压后的 TUM VI 序列目录。

```bash
CORRIDOR4=/path/to/dataset-corridor4_512_16
mkdir -p results
docker run --rm \
  -v "$CORRIDOR4:/data/corridor4:ro" \
  -v "$PWD/results:/results" \
  tiger-vslam \
  --euroc-dir /data/corridor4/mav0 \
  --output /results/corridor4 --image-mode raw --anchor-tracking --stereo-cycle --no-gui
```

在 Linux 主机上通过 X11 运行 GUI 时，挂载当前会话的 Xauthority 文件。

```bash
docker run --rm --hostname "$(hostname)" -e DISPLAY -e XAUTHORITY=/tmp/.Xauthority \
  -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
  -v "${XAUTHORITY:-$HOME/.Xauthority}:/tmp/.Xauthority:ro" \
  -v "$MH01:/data/MH_01_easy:ro" \
  -v "$PWD/results:/results" \
  tiger-vslam --euroc-dir /data/MH_01_easy/mav0 \
  --output /results/mh01_gui --image-mode rectified --stereo-cycle --gui
```

## 算法库与日志

安装后可用 `find_package(TigerVSLAM CONFIG REQUIRED)` 并链接 `TigerVSLAM::core`。应用通过 `tiger_vslam/stereo.h` 的 `StereoSequence` 和 `RunStereo` 传入时间戳、双目图像和标定，可订阅帧、跟踪、地图与回环事件。构建方法和可运行代码见[最小 C++ 接入示例](examples/minimal_stereo/README.md)。

从其他目录启动已安装的命令行程序时，可以显式指定安装的词典。以下示例沿用快速开始的 FBoW 安装位置和 MH_01 数据。

```bash
tiger_source="$PWD"
tiger_prefix="$tiger_source/_deps/tiger_vslam"
cmake --install build-headless --prefix "$tiger_prefix"

LD_LIBRARY_PATH="$tiger_source/_deps/fbow/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$tiger_prefix/bin/tiger_vslam" \
  --loop-vocabulary "$tiger_prefix/share/tiger_vslam/vocabulary/orb_vocab.fbow" \
  --euroc-dir "$tiger_source/results/datasets/MH_01_easy/mav0" \
  --output "$tiger_source/results/mh01_installed" \
  --image-mode rectified --stereo-cycle --max-frames 120 --no-gui
```

默认日志级别为 INFO，终端和输出目录下的 `run.log` 会每隔 20 帧显示位姿。文件模式用 `--pose-every 1` 逐帧显示，用 `--pose-every 0` 关闭位姿打印。ROS1 启动参数为 `pose_every:=N`。每条位姿包含帧号、纳秒时间戳、跟踪状态，以及机体在地图坐标系下的位置（米）和四元数（`qx,qy,qz,qw`）。

文件模式用 `--log-level debug`，ROS1 用 `log_level:=debug`，可以查看左右观测、内点、关键帧、局部 BA 和前端等待等诊断。回环事件记录对应帧与处理结果。

## 输出和验收

| 输出 | 用途 |
| --- | --- |
| `trajectory.csv`、`trajectory.tum` | 最终估计轨迹 |
| `progress.csv`、`progress.tum` | 运行进度轨迹，收尾前保存补检基线 |
| `run.json`、`final_loop_refinement.json` | 运行完成状态，以及适用时的收尾回环补检和优化报告 |
| `runtime_evaluation.json` | GUI 运行结束后的精度摘要 |
| `frontend_stages.csv`、`frontend_waits.csv` | 启用 `--profile-frontend` 后的阶段耗时与等待诊断 |
| `online_poses.csv` | 启用 `--record-online-odometry` 后记录连续里程计位姿与地图修正位姿 |

测试需要 Python 3、NumPy 和 SciPy。从仓库根目录启用无界面构建的测试。

```bash
sudo apt install -y python3-numpy python3-scipy
cmake -S . -B build-headless -DCMAKE_PREFIX_PATH="$PWD/_deps/fbow" \
  -DBUILD_TESTING=ON -DVSLAM_ENABLE_QT_GUI=OFF \
  -DVSLAM_ENABLE_LEGACY=OFF -DVSLAM_ENABLE_ROS=OFF
cmake --build build-headless -j2
(cd build-headless && ctest --output-on-failure)
```

为 CMake 添加 `-DVSLAM_EUROC_MAV0_DIR=/path/to/MH_01_easy/mav0` 后，CTest 还会注册 MH_01 的全序列和精度回归。启用 Qt 的测试构建还会注册 GUI 回归。安装 clang-format 后可运行 `cmake --build build-headless --target format-check`。

对完整 MH_01 轨迹可直接运行独立评价器。该脚本默认计算 1 秒 RPE，GUI 的 RPE 面板使用 2 秒帧对。鱼眼 corridor4 的正式评估需按 `state_groundtruth_estimate0/coverage.csv` 使用分段真值。

```bash
python3 scripts/evaluate_euroc.py \
  /path/to/MH_01_easy/mav0 results/mh01/trajectory.csv
```

点云地图质量评估模块位于 [`scripts/map_quality/`](scripts/map_quality/README.md)，提供无真值条件下的 MME、最近邻间距、SOR 离群点、地图间距离和体素重合度指标，并支持 MME 三维质量可视化及多地图横向对比仪表盘（统一色标、3D 体素、XY 热力图、指标说明表），附 MH_01 与 OV Secondary 的评测结果。先将两个地图做 SE(3) 刚体对齐，再运行：

```bash
python3 scripts/map_quality/evaluate.py \
  --reference reference_map.ply --candidate candidate_aligned.ply \
  --reference-name OV --candidate-name Tiger \
  --output-json scripts/map_quality/results/mh01_ov_vs_tiger/metrics.json

python3 scripts/map_quality/compare_mme.py /path/to/map.pcd
```

## 工程目录

| 位置 | 内容 |
| --- | --- |
| `src/app/`、`src/pipeline/` | 命令行入口、帧级流程、收尾调度及运行遥测 |
| `src/camera/`、`src/frontend/` | 相机几何、观测契约、针孔和原始鱼眼跟踪 |
| `src/local_mapping/`、`src/map/` | 局部 BA、关键帧和地图点生命周期、地图版本及观测索引 |
| `src/loop/`、`src/optimization/` | 在线回环、位姿图、收尾联合优化及可选惯性和光度优化 |
| `src/visualization/`、`src/io/`、`src/legacy/` | Qt 调试界面、数据读取、地图导出、仿真和 ROS1 入口 |
| `include/tiger_vslam/` | C++ 头文件，使用 `tiger_vslam/…` 引用 |
| `cmake/`、`tests/` | 构建目标、自动化测试、夹具及仿真数据生成器 |
| `data/`、`scripts/`、`launch/` | 回环词典、数据集适配元数据、评估和校准脚本、地图质量评估模块、ROS1 启动文件 |
| `assets/`、`resources/` | 标志、运行演示动图/视频和 Qt 资源 |
| `Dockerfile`、`.dockerignore` | 可直接构建和运行本工程的容器镜像 |

旧版单目定位也使用 ROS1 包名 `tiger_vslam`。`roslaunch tiger_vslam tiger_vslam.launch` 启动定位节点。播放 MH_01 ROS bag 时，使用 `roslaunch tiger_vslam euroc_mh01.launch bag:=… camera_calibration:=…`。

## 许可证

TigerCub SLAM 以 [GNU General Public License v3.0](LICENSE) 发布。你可以自由使用、修改和分发本项目，但对外分发衍生作品时必须同样以 GPL-3.0 开放源代码并提供完整对应源码。

项目依赖的第三方库保留各自许可证：OpenCV（Apache-2.0）、Eigen（MPL-2.0）、Ceres Solver（BSD-3-Clause）、Qt（LGPL-3.0）、Pangolin（MIT）、FBoW（MIT）和 yaml-cpp（MIT）。Qt 以动态链接方式使用，分发二进制时请同时遵守 LGPL 的相关要求。

## 引用与致谢

如果 TigerCub SLAM 对你的研究或产品有帮助，欢迎在成果中注明项目名称与仓库地址。项目中的相机模型、回环与优化流程参考了公开的视觉 SLAM 文献与开源实现，相关出处见[算法架构与原始鱼眼流程](docs/architecture/algorithm-flow.md)。

[算法架构与原始鱼眼流程](docs/architecture/algorithm-flow.md)

独立工程以原仓库提交 `d2823f6` 为提取基线。[源码迁移清单](docs/source-inventory.tsv)记录原始及当前位置。[前后端分离设计方案](docs/design/VSLAM前后端分离工程设计方案.md)及阶段记录保留了当时的路径和实验条件。
