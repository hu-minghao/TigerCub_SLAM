# 苏州第二包第 189 帧为什么卡住

2026-12-27 · 基于 `1fd1f24` · `suzhou_vins2_image.bag` · 单目 VI 纯在线

**卡顿出现在前端第一次调用 ORB 检测时。** 本机的 OpenCV 在处理 CPU 图像时也可能同步探测 OpenCL 设备。让实时单目 VI 默认跳过这次探测后，实机开、关可视化完整回放均无超过 500 ms 的前端帧。无需关闭可视化、降低跟踪预算或跳过重定位。

## 现场时间线

[原始全程记录](README.md#第-189-帧的停顿)里，帧号从 0 计，选中帧 189 的时间戳为 `1769561528798372507`。前端总耗时 1,317.15 ms，其中重定位占 1,283.99 ms。该帧提交给 Qt 后 8.76 ms 完成绘制，排队仅 0.11 ms。前后两次画面更新相隔 1,358.85 ms，绝大多数时间用来等待下一幅处理结果。

![同一时间尺度下，原始记录在前端长帧中途停止发布 IMU，修复后各条时间线连续](relocalization.svg)

1. [前端跟踪](../../../src/frontend/frame_tracker.cpp)在观测少于 50 条时可以尝试补强。此帧光流从 51 条参考跟踪到 48 条。该帧最终有 103 条观测，状态为 `tracking`。这个分支可以在跟踪成功时执行。回环、独立重访、终局优化均已关闭。
2. [建立重定位索引](../../../src/frontend/stereo_relocalization.cpp)用已有关键点计算描述子。[快照重定位](../../../src/frontend/snapshot_relocalization.cpp)首次调用 `orb_->detectAndCompute`，需要从图像中检测关键点。单独对 `cv::Mat` 重复这两个调用，只有首次检测触发平台枚举。
3. 图像持续未推进时，[IMU 回放线程](../../../src/optimization/imu_playback.cpp)会到达[允许的超前范围](../../../src/optimization/online_vislam.cpp)，等待图像时钟更新。本配置的超前参数为 150 ms。最长实际发布间隔 1,177.31 ms，对应两个 IMU 包的采样时间只相差 9.99 ms。改变播放时钟或补发虚构测量都会掩盖卡点，因此保留原同步策略。

## 怎样区分驱动探测与可视化开销

**实机复查。** 用同一个 Qt 可执行文件串行播放前 215 帧，固定所有跟踪参数，不叠加 RTK。未修复时，关界面的第 189 帧用时 101.92 ms，其中重定位 78.70 ms。开界面用时 146.23 ms，其中重定位 123.74 ms。两次都出现首次调用偏慢，均未原样复现现场的 1.3 秒。两次时间差不能直接当作渲染成本。

**分段计时。** 另用临时插桩程序和 Qt 离屏显示，把首次重定位拆分计时。默认设置下 ORB 检测和描述子计算为 112.07 ms，匹配为 1.46 ms，后续候选处理为 0.01 ms。禁用 OpenCV 的 OpenCL 运行库后，三段分别为 12.64、1.28 和 0.01 ms。插桩只用于定位，正式对照使用常规 Release 程序。

**受控延迟实验。** 只在测试进程中加载模拟的 OpenCL 库，让 `clGetPlatformIDs` 等待 1,260 ms 后返回无平台。前 215 帧使用同一份旧版 Qt 程序，开界面为离屏 Qt，均不显示 RTK。这是人为注入的延迟，不代表现场实测驱动初始化时长。

| OpenCV 策略 | Qt 界面 | 枚举次数 | 第 189 帧 / ms | 重定位 / ms | IMU 最长发布间隔 / ms |
|---|---|---:|---:|---:|---:|
| 旧默认 | 开 | 1 | 1,307.10 | 1,272.48 | 1,167.25 |
| 旧默认 | 关 | 1 | 1,307.35 | 1,275.28 | 1,167.43 |
| 禁用探测 | 开 | 0 | 45.93 | 12.18 | 12.87 |
| 禁用探测 | 关 | 0 | 35.49 | 11.56 | 12.93 |

绕过脚本直接运行重编译的 Qt 和无界面程序，默认均为零次枚举。再显式指定相同的模拟运行库，出现一次枚举，前端用时 1,311.03 ms。实验证实这条路径足以同时造成画面与 IMU 发布停顿。原始日志没有驱动内部计时，无法精确分摊当时的调度等待与设备初始化耗时。

## 修复和适用范围

[启动脚本](../../../scripts/run_vislam_accuracy.sh)在确定各模式的跟踪预算后设置 `OPENCV_OPENCL_RUNTIME=disabled`。直接运行 [tiger_vslam](../../../src/app/euroc_cli.cpp) 也会在启动 Qt 和跟踪线程前应用相同默认值。作用域为当前进程，库调用方的环境保持不变。

- 适用于启用实时预算、异步历史图、按 IMU 时钟播放的单目 VI，覆盖 `--vins-mono --vehicle-ground`，开关界面均生效。
- 双目、纯视觉、同步历史图、`--offline-imu` 和 `--no-realtime-priority` 沿用原行为。KITTI 和 `--vehicle-vi` 的脚本配置自带非实时预算。
- 用户设置的 `OPENCV_OPENCL_RUNTIME` 或 `OPENCV_OPENCL_DEVICE` 优先，可能重新触发设备枚举。Qt 的绘制方式、ORB 数量、历史关键帧、短窗和优化权重均保持不变。

## 第二包完整回放

沿用原命令和[相同输入](inputs.sha256)，按 IMU 时钟回放，地面观测、成熟点重匹配和空间关键帧均开启。相机按 15 Hz 选中 2,087 帧，单目初始化后从第 43 帧开始有 2,044 条逐帧计时。实机两次补测指定同一个 Qt 二进制文件，仅用启动脚本应用新默认值，桌面模式显示 RTK，关界面仅在结束后评分。另将重编译的程序与脚本一起做一次离屏 Qt 全程验证。每个条件一次，不能根据小幅波动判断哪种模式更快。

| 条件 | 帧 189 总计 / 重定位 (ms) | 前端 P90 / P99 (ms) | 前端最慢 (ms) | 超 50 / 500 ms 帧数 | IMU 最长发布间隔 (ms) | 在线 / 逐包 IMU ATE (cm) |
|---|---:|---:|---:|---:|---:|---:|
| 原始桌面记录 | 1,317.15 / 1,283.99 | 40.23 / 48.63 | 1,317.15 | 9 / 1 | 1,177.31 | 50.05 / 50.10 |
| 修复后实机桌面 | 34.43 / 11.25 | 36.48 / 46.61 | 55.12 | 4 / 0 | 20.06 | 50.04 / 50.09 |
| 修复后实机关界面 | 43.44 / 11.76 | 36.22 / 48.43 | 58.11 | 14 / 0 | 20.04 | 50.04 / 50.09 |
| 重编译后 Qt 离屏 | 44.73 / 11.52 | 38.66 / 48.09 | 95.50 | 11 / 0 | 20.06 | 49.99 / 50.04 |

- **显示。** 实机桌面绘制 2,044 帧，未跳过已提交画面。最长相邻绘制间隔从 1,358.85 ms 降至 105.47 ms，提交至绘制 P90 为 12.48 ms，前端开始至绘制 P90 为 47.11 ms。两次实机补测均未出现前端耗时超过相邻图像周期的情况。即使将缺少计时的 43 帧全部按超时计算，实机开关界面仍分别至少有 97.75% 和 97.27% 的输入帧在 50 ms 内。
- **完整性。** 四份记录的 11 个重定位帧号完全一致。2,030 个在线机体位姿从第 57 帧连续到第 2,086 帧，13,529 个 IMU 包属于同一段，两种输出的时间戳序列分别一致。实机两次补测中最长发布间隔对应传感器自身 20.06 ms 的采样间隔。
- **精度。** RTK 仅作为参考。`online_vi_global.csv` 取 1,545 个共同有效曝光时刻，使用各帧实际估计的时差，四组均为 +40 ms。`imu_odometry.csv` 按 IMU 时间戳单独评 10,270 个有效包。最大插值间隙 150 ms，天线杆臂取零，固定尺度 SE(3) 对齐。未执行终局求解。各组 ATE 差异小于 1 mm。
- **剩余波动。** 离屏第 977 帧耗时 95.50 ms，其中 80.73 ms 记为 `unattributed_ms`。从后端采样时钟看，延迟出现在提交本帧给局部建图之前。该帧没有调用重定位，快照等待 0.93 ms，短窗求解 4.16 ms，提交 Qt 后 8.74 ms 绘制完成，IMU 仍约每 10 ms 发布。实机开、关界面这帧分别为 18.27、16.42 ms。现有计时无法确定剩余耗时的具体来源。

[未取整对照数据](relocalization-metrics.json)区分完整回放、215 帧实机复查、分段计时与模拟枚举。现场目录为 `results/suzhou2-mono-vio-20261227-171533`，补测在 `results/suzhou-relocalization-20261227/`。模拟数据仅用于定位。

## 如何复查

在仓库根目录执行。`--check-config` 只检查配置。新版本默认显示 `opencv_opencl_runtime=disabled`，显示 `configured` 时应检查环境中是否显式选择了设备或运行库。两次回放都指定同一个 Qt 程序，关界面时也不切换二进制文件。

```bash
source /opt/ros/noetic/setup.bash
export TIGER_VSLAM_BIN="$PWD/build/extras/tiger_vslam"
vins="$HOME/vslam/catkin_vins_fusion_ws"
bag="$HOME/data/suzhou_vins2_image.bag"
rtk="$vins/output/rtk_trj_2/rtk_trj.txt"
out="results/suzhou2-gui-check-$(date +%Y%m%d-%H%M%S)"
run=(./scripts/run_vislam_accuracy.sh --vins-mono "$vins/yuanxiang/yuanxiang_mono_imu_config.yaml"
     --vehicle-ground --online-only --loop-model off --no-revisits --rtk-reference "$rtk")
"${run[@]}" --gui --check-config "$bag" "$out/gui"
"${run[@]}" --gui --exit-on-finish "$bag" "$out/gui"
"${run[@]}" "$bag" "$out/nogui"
python3 scripts/vislam_runtime_report.py "$out/gui" "$out/nogui"
python3 scripts/evaluate_rtk_vislam.py "$rtk" "$out/gui" "$out/nogui"
```

[运行报告](../../../scripts/vislam_runtime_report.py)中的 `first_relocalization` 是第一个重定位计时大于零的帧，`slowest_frontend_frame` 是前端总耗时最大的帧。两者均按帧号与 `display_timing.csv` 匹配，仅对实际绘制的帧报告 `delivery_to_paint_ms`。有前一幅画面时，`paint_interval_ms` 表示两次绘制之间的墙钟间隔，包含等下一帧结果的时间。

2026-12-27 回归检查通过，Qt 构建 162/162，无界面构建 159/159。使用更新后的报告工具重算[此前六组对照](snapshot-metrics.json)，摘要与原文件逐字节一致。
